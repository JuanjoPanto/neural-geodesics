import os
import subprocess
import tempfile
import webbrowser
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import torch
from scipy.integrate import solve_bvp


def _xyz(theta, z):
    radio = np.sqrt(1 + z**2)
    return dict(x=radio * np.cos(theta), y=radio * np.sin(theta), z=z)


def _arc_length(coordinates):
    theta, z = np.asarray(coordinates, dtype=float)
    xyz = _xyz(theta, z)
    samples = np.stack((xyz['x'], xyz['y'], xyz['z']), axis=1)
    return np.linalg.norm(np.diff(samples, axis=0), axis=1).sum()


def _referencia(par, malla):
    a, za, b, zb = par
    giro = (b - a + np.pi) % (2 * np.pi) - np.pi
    inicio = np.array([a, za])
    final = np.array([a + giro, zb])

    def ecuacion(t, estado):
        _, z, vt, vz = estado
        r2 = 1 + z**2
        return np.vstack((vt, vz, -2*z*vz*vt/r2,
                          z*(r2*vt**2 - vz**2/r2)/(1 + 2*z**2)))

    def bordes(u, v):
        return np.r_[u[:2] - inicio, v[:2] - final]

    inicial = np.vstack((a + malla*giro, za + malla*(zb-za),
                         np.full_like(malla, giro), np.full_like(malla, zb-za)))
    sol = solve_bvp(ecuacion, bordes, malla, inicial, tol=1e-6)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.sol(malla)[:2]


def _figura(curva, muestrear_superficie, l, *, english=False):
    pares = torch.stack((*muestrear_superficie(5, l),
                         *muestrear_superficie(5, l)), dim=1)
    t = torch.linspace(0, 1, 200, device=pares.device, dtype=pares.dtype)
    with torch.no_grad():
        pred = curva(pares[:, None, :].expand(-1, len(t), -1),
                     t.view(1, -1, 1).expand(5, -1, -1)).cpu().numpy()

    malla = t.cpu().double().numpy()
    theta, z = np.meshgrid(np.linspace(0, 2*np.pi, 96), np.linspace(-l, l, 64))
    fig = go.Figure(go.Surface(**_xyz(theta, z), opacity=0.15, showscale=False,
                              colorscale=[[0, '#98a9b5'], [1, '#98a9b5']],
                              hoverinfo='skip', showlegend=False))
    colores = ['#1766a5', '#c25810', '#147052', '#af2752', '#693f9d']
    for i, (par, color) in enumerate(zip(pares.cpu().double().numpy(), colores), 1):
        referencia = _referencia(par, malla)
        grupo = f'Pair {i}' if english else f'Par {i}'
        predicted_length = _arc_length(pred[i-1].T)
        reference_length = _arc_length(referencia)
        ratio = f'{predicted_length / reference_length:.5f}' if reference_length > 0 else '—'
        for coordenadas, nombre, ancho, estilo in (
            (pred[i-1].T, 'Red', 7, 'solid'), (referencia, 'Mínima', 4, 'dash')
        ):
            if english:
                nombre = 'Prediction' if estilo == 'solid' else 'Reference geodesic'
            if estilo == 'solid':
                nombre += f' · L ≈ {predicted_length:.5f} · Lpred/Lref ≈ {ratio}'
            else:
                nombre += f' · L ≈ {reference_length:.5f}'
            fig.add_scatter3d(**_xyz(*coordenadas), mode='lines',
                              name=f'{grupo} · {nombre}', legendgroup=grupo,
                              line=dict(color=color, width=ancho, dash=estilo))
        fig.add_scatter3d(**_xyz(par[::2], par[1::2]), mode='markers+text',
                          text=[f'P{i}', f'Q{i}'], textposition='top center',
                          marker=dict(size=4, color=color), legendgroup=grupo,
                          showlegend=False)

    fig.update_layout(title='Hiperboloide · Cinco predicciones y sus geodésicas mínimas',
                      template='plotly_white', margin=dict(l=0, r=0, t=55, b=0),
                      legend=dict(groupclick='toggleitem'),
                      scene=dict(aspectmode='data', dragmode='orbit'))
    if english:
        fig.update_layout(title='Hyperboloid · Five predictions and their reference geodesics')
    return fig


def show_five_geodesics(predict_curve, sample_surface, height_limit, *, fullscreen=False):
    fig = _figura(predict_curve, sample_surface, height_limit, english=True)
    if fullscreen:
        return _open_fullscreen(fig)
    fig.show(renderer='plotly_mimetype', config=dict(scrollZoom=True, responsive=True, displaylogo=False))


def mostrar_cinco_geodesicas(curva, muestrear_superficie, l):
    fig = _figura(curva, muestrear_superficie, l)
    return _open_fullscreen(fig)


def _open_fullscreen(fig):
    archivo = Path(__file__).with_name('geodesicas_5_pares.html').resolve()
    grafica = fig.to_html(full_html=False, default_height='100vh',
                          config=dict(scrollZoom=True, responsive=True, displaylogo=False))
    archivo.write_text('<!doctype html><html lang="es"><meta charset="utf-8">'
                       '<title>Cinco geodésicas del hiperboloide</title>'
                       '<style>body{margin:0}</style><body>' + grafica + '</body></html>',
                       encoding='utf-8')
    edge = Path(os.environ.get('ProgramFiles(x86)', '')) / 'Microsoft/Edge/Application/msedge.exe'
    if edge.is_file():
        perfil = Path(tempfile.gettempdir()) / 'geodesicas-visor-edge'
        subprocess.Popen([str(edge), '--no-first-run', '--no-default-browser-check',
                          f'--user-data-dir={perfil}', '--new-window', '--start-fullscreen',
                          archivo.as_uri()])
    else:
        webbrowser.open_new_tab(archivo.as_uri())
    return archivo
