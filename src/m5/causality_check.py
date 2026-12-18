"""Teste de invariância temporal dos atributos do LightGBM.

Execute na raiz do projeto com python src/causality_check.py.
O programa usa somente treino, calendário e preços. Não lê as vendas de teste,
não altera os dados originais e não treina o modelo. Verifica se perturbações
específicas das vendas posteriores ao corte alteram os atributos ou a escala.
Não constitui prova geral de ausência de vazamento ou de causalidade.
"""
import hashlib
from unittest.mock import patch

import bottomup as model
import numpy as np
import pandas as pd


def signature(a):
    a = np.ascontiguousarray(a)
    return a.shape, a.dtype.str, hashlib.sha256(a).digest()


def snapshot(y, meta, cal, prices, weeks, cut, training=False):
    """Avalia uma única origem com a implementação original de feature_blocks.

    O gerador escolhe uma série de origens semanais para treino e acrescenta
    uma origem final para prever os 28 dias. Para isolar uma origem sem mudar
    os cálculos, substituímos apenas a lista das datas de treino em memória.
    A origem final é definida pelo número de dias já conhecidos. No teste de
    treino, verificamos também que a alteração muda os rótulos escolhidos.
    """
    t = model.T if training else cut
    h = model.H
    schedule = (t - h - 7 * 93, t - h + 1, 7)
    if training:
        assert cut in range(*schedule)

    def select_origin(*args):
        if args == schedule:
            return [cut] if training else []
        return range(*args)

    signatures = []
    with patch.object(model, 'T', t), patch.object(model, 'range', select_origin, create=True):
        blocks = model.feature_blocks(y, meta, cal, prices, weeks)
        try:
            for day in range(1 if training else h):
                future, names, x, base, value = next(blocks)
                assert future == (not training)
                assert len(names) == x.shape[1] == 42
                if future:
                    assert x.shape[0] == len(meta)
                    assert np.all(x[:, names.index('horizon')] == day + 1)
                signatures.append((names, signature(x), signature(base), signature(value)))
        finally:
            blocks.close()
    return signatures


def main():
    t, h = model.T, model.H
    train = pd.read_csv(model.D / 'sales_train_evaluation.csv',
                        dtype={f'd_{i}': 'int16' for i in range(1, t + 1)})
    assert train.columns[5:].tolist() == [f'd_{i}' for i in range(1, t + 1)]
    meta = train.iloc[:, :5].copy()
    y = np.ascontiguousarray(train.iloc[:, 5:].values)
    del train
    assert y.shape == (30490, t)
    cal = pd.read_csv(model.D / 'calendar.csv').iloc[:t + h]
    prices, weeks = model.prices(meta, cal)
    missing = (~np.isfinite(prices[:, weeks[t:t + h]])).sum()
    print(f'Preços ausentes no horizonte final: {missing} de {h*len(meta)}.')
    assert missing == 0
    assert np.argmax(np.isfinite(prices), axis=1).max() <= weeks[t - 1]
    for cut, fill in [(t - h - 7*93, 0), (t - h, 1000), (t, 1000)]:
        # Para o corte final, acrescentar 28 colunas artificiais é a única
        # forma de alterar vendas futuras, pois o treino termina no dia 1941.
        altered = np.full((len(y), t + h), fill, dtype=y.dtype)
        altered[:, :cut] = y[:, :cut]
        for training in ([True, False] if cut < t else [False]):
            args = (meta, cal, prices, weeks, cut, training)
            reference = snapshot(y, *args)
            changed = snapshot(altered, *args)
            for a, b in zip(reference, changed, strict=True):
                assert a[:3] == b[:3], f'Divergência nos atributos ou escala após d_{cut}'
                # No treino, value é o rótulo. Na previsão, é a máscara de preços.
                assert (a[3] != b[3]) == training
            stage = 'treino, rótulos alterados' if training else 'previsão, 28 horizontes'
            print(f'PASS d_{cut} ({stage}), 42 atributos e escala idênticos.')
        del altered


if __name__ == '__main__':
    main()
