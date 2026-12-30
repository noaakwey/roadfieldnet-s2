"""Общие пути и сетка. Папка данных задаётся переменной окружения S2FIELDS_DATA."""
import os
from pathlib import Path
ENV = Path(__file__).parents[1] / ".env"                  # личные настройки: строки ИМЯ=значение, в git не попадают
if ENV.exists():
    for s in ENV.read_text(encoding="utf8").splitlines():
        if "=" in s and s.strip()[0] != "#": k, v = s.split("=", 1); os.environ.setdefault(k.strip(), v.strip())
DATA = Path(os.environ.get("S2FIELDS_DATA", "data"))      # папка данных
EE_PROJECT = os.environ.get("EE_PROJECT")                 # ваш проект Google Earth Engine
TILES = DATA / "tiles"; LAB = DATA / "lab"; N = 2000  # метки: пиксели 5 м на плитку
T_SHP = DATA / "source/tatarstan.shp"                      # эталон: контуры Татарстана (kod = 1)
S_GPKG = DATA / "source/chuvashia.gpkg"                    # эталон: контуры Чувашии
S_QC = DATA / "source/chuvashia_qc.gpkg"                   # слой rejected: отбракованные контуры
EPSG = 32639
X0, Y1 = 180090, 6316450      # начало сетки = угол композита 2026
TILE_M, TPX = 10000, 1000     # плитка 10 км, 10 м/пиксель
YEARS = (2024, 2025, 2026)
PERIODS = (("05-01", "05-31"), ("07-01", "07-31"), ("09-01", "09-30"))
BANDS = ("B2", "B3", "B4", "B8", "B11")
MAXV = (3000, 3000, 3000, 5000, 4500)
UP = 2                        # выход модели и метки: 5 м


def tile_bounds(r, c):
    x, y = X0 + c * TILE_M, Y1 - r * TILE_M
    return x, y - TILE_M, x + TILE_M, y
