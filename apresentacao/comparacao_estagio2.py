"""Quadro "em condições iguais" do slide 9: troca só o modelo do Estágio 2 e mantém todo o resto da receita final.

Dados, rótulos, C2, enxames, pesos, portão do Estágio 1, notas da CNN 1D e corte aninhado vêm do próprio caderno: este script
executa as células dele até a do corte. Os outros modelos têm as configurações da §9 da versão completa (commit 592fef0), sem
novo ajuste, com média das 3 sementes do caderno.

Uso (com os dados e os caches do Zenodo já na pasta do projeto, como explica o README):
    python apresentacao/comparacao_estagio2.py                      # os quatro modelos
    python apresentacao/comparacao_estagio2.py logistica arvores    # só alguns

Sem os caches, as células do caderno treinam os dois estágios do zero, o que é demorado.
"""
import argparse
import contextlib
import io
import json
import os
import warnings
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from torch import nn

RAIZ = Path(__file__).resolve().parents[1]
CADERNO = RAIZ / 'notebooks/detector_ternario_treinamento_teste_aplicacao.ipynb'
NOMES = {'mlp': 'MLP', 'svm': 'SVM (RBF)', 'logistica': 'Logística', 'arvores': 'Árvores'}


def carregar_caderno():
    """Executa as células de código do caderno, até a que define o corte aninhado, e devolve as variáveis."""
    amb = {'__name__': 'caderno'}
    for celula in json.loads(CADERNO.read_text(encoding='utf-8'))['cells']:
        if celula['cell_type'] != 'code':
            continue
        codigo = ''.join(celula['source'])
        codigo = codigo.replace('from IPython.display import display', 'display = print').replace('allow_pickle=True', 'allow_pickle=False')
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(codigo, 'caderno', 'exec'), amb)
        plt.close('all')
        if 'def escolher_corte' in codigo:
            return amb
    raise RuntimeError('Não achei a célula do corte aninhado no caderno.')


class MLP(nn.Module):   # 80 -> 128 -> 64 -> 1
    def __init__(self):
        super().__init__()
        self.rede = nn.Sequential(nn.Linear(80, 128), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, x):
        return self.rede(x)


def notas(N, tipo, semente, X, y, w, X_teste):
    """Treina um modelo do Estágio 2 e devolve a nota de Aedes de cada janela de teste."""
    prob = lambda m: m.fit(X, y, sample_weight=w).predict_proba(X_teste)[:, 1]
    if tipo == 'logistica':
        return prob(LogisticRegression(C=0.5, max_iter=5000))
    if tipo == 'svm':
        return prob(SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=semente))
    if tipo == 'arvores':   # média de boosting e Extra Trees
        boosting = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, l2_regularization=1.0,
                                                  min_samples_leaf=12, random_state=semente)
        floresta = ExtraTreesClassifier(n_estimators=400, min_samples_leaf=2, n_jobs=-1, random_state=semente)
        return (prob(boosting) + prob(floresta)) / 2
    cnn = N['CNN1DEstagio2']
    N['CNN1DEstagio2'] = MLP   # mesmo laço de treino da CNN, com outra rede
    try:
        rede = N['treinar_cnn_e2'](X, y, w, semente)
    finally:
        N['CNN1DEstagio2'] = cnn
    return N['prever_cnn_e2'](rede, X_teste)


def avaliar(N, nome, oof, internas):
    """Mesma regra da §6 do caderno: corte de cada dia escolhido só com os outros três."""
    ses, y, pm = N['PW_SES'], N['PW_Y'], N['pm_oof']
    valido = ses != '30/09 ref'
    corte = {d: N['escolher_corte'](N['montar_internas'](N['RES_P']['E1_int'], d), N['montar_internas'](internas, d),
                                    (ses != d) & valido)[0] for d in N['SESSOES']}
    aviso = (pm > 0.5) & (oof > np.array([corte.get(s, np.inf) for s in ses]))
    conta = lambda c: (int(aviso[valido & (y == c)].sum()), int((valido & (y == c)).sum()))
    (a, na), (o, no), (r, nr) = conta(2), conta(1), conta(0)
    print(f'{nome:12s} {a / na:12.1%} {f"{o}/{no}":>16s} {f"{r}/{nr}":>14s}', flush=True)


def main():
    ap = argparse.ArgumentParser(description='Compara modelos do Estágio 2 em condições iguais (quadro do slide 9).')
    ap.add_argument('modelos', nargs='*', help='mlp, svm, logistica, arvores (padrão: todos)')
    modelos = ap.parse_args().modelos or list(NOMES)
    if set(modelos) - set(NOMES):
        ap.error(f'modelos possíveis: {", ".join(NOMES)}')
    os.chdir(RAIZ)
    warnings.filterwarnings('ignore')
    N = carregar_caderno()
    T, ses, dias = N['montar_tabela_e2_enxames'](), N['PW_SES'], N['SESSOES']

    def prever(tipo, semente, treino, teste):
        linhas = np.r_[N['idx_all'], T.I_BASE, T.I[np.isin(ses, treino)], T.I_ARD[np.isin(T.SES_ARD, treino)]]
        mosquito = linhas[T.Y[linhas] > 0]
        y = (T.Y[mosquito] == 2).astype(float)
        return notas(N, tipo, semente, T.X[mosquito], y, N['pesos_por_fonte'](y, T.F[mosquito]), T.X[T.I[teste]])

    print(f'{"Estágio 2":12s} {"detecta":>12s} {"outro → aviso":>16s} {"ruído → aviso":>14s}')
    avaliar(N, 'CNN 1D', np.array(N['RES_P']['E2_oof']), N['RES_P']['E2_int'])
    for tipo in modelos:
        sementes = N['SEMENTES'][:1] if tipo == 'logistica' else N['SEMENTES']   # a logística não depende da semente
        media = lambda treino, teste: np.mean([prever(tipo, s, treino, teste) for s in sementes], axis=0)
        oof = np.zeros(len(ses))
        for d in dias:
            oof[ses == d] = media([x for x in dias if x != d], ses == d)
        internas = {f'{a}|{b}': media([x for x in dias if x not in (a, b)], np.isin(ses, [a, b])) for a, b in combinations(dias, 2)}
        avaliar(N, NOMES[tipo], oof, internas)


if __name__ == '__main__':
    main()
