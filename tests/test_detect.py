"""Testes da fronteira com o YOLO (Task 4).

Cobre a Design Property 5 (filtragem restrita ao teste). A parte que envolve o modelo
``ultralytics`` é exercitada no teste de integração da Task 9, não aqui.
"""

import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from p2.detect import filtrar_teste

PAPEIS = ["treino", "validacao", "teste", "TESTE", " teste ", "Treino"]


# --- Property 5: avaliação restrita ao teste (Req 3.3) ---
@settings(max_examples=100, deadline=None)
@given(
    papeis=st.lists(st.sampled_from(PAPEIS), min_size=0, max_size=30),
)
def test_prop5_apenas_teste(papeis):
    df = pd.DataFrame(
        {
            "papel": papeis,
            "frame": list(range(len(papeis))),
        }
    )
    out = filtrar_teste(df)
    papel_norm = out["papel"].astype(str).str.strip().str.lower()
    assert (papel_norm == "teste").all()
    # Quantidade bate com o número de quadros de teste na entrada.
    esperado = sum(1 for p in papeis if p.strip().lower() == "teste")
    assert len(out) == esperado


def test_filtrar_teste_sem_coluna_papel():
    df = pd.DataFrame({"frame": [1, 2, 3]})
    try:
        filtrar_teste(df)
        assert False, "esperava ValueError"
    except ValueError:
        pass
