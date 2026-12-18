from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
PASTA_ORIGEM = BASE_DIR / "dados" / "data 2001-2022"
PASTA_SAIDA = BASE_DIR / "dados_processados" / "icnf_2017_2022_limpos"
FICHEIRO_CONSOLIDADO = BASE_DIR / "dados_processados" / "icnf_2017_2022_limpo.csv"


def carregar_ficheiro_bruto(caminho: Path) -> pd.DataFrame:
    return pd.read_csv(caminho, sep="|", low_memory=False, encoding="utf-8-sig")


def filtrar_registos_validos(df: pd.DataFrame) -> pd.DataFrame:
    if "FALSOALARME" not in df.columns:
        raise KeyError("A coluna FALSOALARME não existe no ficheiro de origem.")

    df_filtrado = df.copy()
    falsoalarme = pd.to_numeric(df_filtrado["FALSOALARME"], errors="coerce").fillna(1)
    df_filtrado = df_filtrado[falsoalarme == 0]

    for coluna in ("DISTRITO", "DATAALERTA", "LAT", "LON"):
        if coluna not in df_filtrado.columns:
            raise KeyError(f"A coluna {coluna} não existe no ficheiro de origem.")

    df_filtrado = df_filtrado[df_filtrado["DISTRITO"].notna()]
    df_filtrado = df_filtrado[df_filtrado["DATAALERTA"].notna()]
    df_filtrado = df_filtrado[df_filtrado["LAT"].notna()]
    df_filtrado = df_filtrado[df_filtrado["LON"].notna()]
    df_filtrado = df_filtrado.reset_index(drop=True)
    return df_filtrado


def main() -> None:
    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)

    dfs = []

    for ano in range(2017, 2023):
        caminho_ano = PASTA_ORIGEM / f"{ano}.csv"
        if not caminho_ano.exists():
            raise FileNotFoundError(f"Não foi encontrado o ficheiro {caminho_ano}")

        df_bruto = carregar_ficheiro_bruto(caminho_ano)
        df_limpo = filtrar_registos_validos(df_bruto)
        df_limpo.to_csv(PASTA_SAIDA / f"{ano}_limpo.csv", index=False)
        dfs.append(df_limpo)

    dataset_consolidado = pd.concat(dfs, ignore_index=True)
    dataset_consolidado.to_csv(FICHEIRO_CONSOLIDADO, index=False)


if __name__ == "__main__":
    main()
