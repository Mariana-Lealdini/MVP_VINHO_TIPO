"""Configurações da API: caminhos dos arquivos e dados de integridade do modelo."""

from pathlib import Path

PASTA_API = Path(__file__).resolve().parent
PASTA_ML = PASTA_API / "MachineLearning"

PASTA_PIPELINES = PASTA_ML / "pipelines"

CAMINHO_MODELO = PASTA_PIPELINES / "modelo_vinhos.pkl"
CAMINHO_DADOS_TESTE = PASTA_ML / "data" / "vinhos_teste.csv"

# SHA-256 gerado na seção 9 do notebook. Deve ser atualizado sempre que o modelo for trocado.
HASH_MODELO = "a9c7979cf8a085a90715b9080b4fe55a772b9cd3f0c39cb779f73efa62b9f97e"

# Modelos otimizados de outros algoritmos, exportados na seção 9 do notebook.
# São usados apenas no PyTest, para mostrar que o teste de desempenho recusa modelos piores.
CAMINHO_MODELO_ARVORE = PASTA_PIPELINES / "modelo_arvore.pkl"
HASH_MODELO_ARVORE = "fa82b6bf6b5b4cf6a9b4182bd268860b7a7fd624bcaf8e2a26561f0b8dddb4d4"
CAMINHO_MODELO_NB = PASTA_PIPELINES / "modelo_nb.pkl"
HASH_MODELO_NB = "df464177aab3190da871329403ce77cb08b1f760f19b3988fde30c73415cc962"

ATRIBUTOS = [
    "acidez_fixa",
    "acidez_volatil",
    "acido_citrico",
    "acucar_residual",
    "cloretos",
    "dioxido_enxofre_livre",
    "dioxido_enxofre_total",
    "densidade",
    "ph",
    "sulfatos",
    "alcool",
]
COLUNA_CLASSE = "tipo"
ORDEM_CLASSES = ["tinto", "branco"]
