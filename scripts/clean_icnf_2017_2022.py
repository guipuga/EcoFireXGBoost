"""Clean and consolidate official ICNF Portugal wildfire logs (2017-2022)."""

from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "dados" / "data 2001-2022"
OUT_DIR = BASE_DIR / "dados_processados" / "icnf_2017_2022_limpos"
CONSOLIDATED_PATH = BASE_DIR / "dados_processados" / "icnf_2017_2022_limpo.csv"

REQUIRED_COLUMNS = ("FALSOALARME", "DISTRITO", "DATAALERTA", "LAT", "LON")


def load_raw_icnf_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="|", low_memory=False, encoding="utf-8-sig")


def filter_valid_ignitions(df: pd.DataFrame) -> pd.DataFrame:
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required ICNF columns: {missing}")

    cleaned = df.copy()
    false_alarm = pd.to_numeric(cleaned["FALSOALARME"], errors="coerce").fillna(1)
    cleaned = cleaned[false_alarm == 0]
    cleaned = cleaned.dropna(subset=["DISTRITO", "DATAALERTA", "LAT", "LON"])
    return cleaned.reset_index(drop=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frames = []

    for year in range(2017, 2023):
        source_path = RAW_DIR / f"{year}.csv"
        if not source_path.exists():
            raise FileNotFoundError(f"Missing raw ICNF file: {source_path}")

        raw_df = load_raw_icnf_csv(source_path)
        clean_df = filter_valid_ignitions(raw_df)
        clean_df.to_csv(OUT_DIR / f"{year}_limpo.csv", index=False)
        frames.append(clean_df)
        print(f"[{year}] {len(raw_df):,} raw -> {len(clean_df):,} valid ignitions")

    consolidated = pd.concat(frames, ignore_index=True)
    consolidated.to_csv(CONSOLIDATED_PATH, index=False)
    print(f"Saved consolidated dataset ({len(consolidated):,} rows) -> {CONSOLIDATED_PATH}")


if __name__ == "__main__":
    main()
