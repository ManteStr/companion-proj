# Žaidėjo kompanionas (Player Companion)

Projektas pagal užduoties *Penkios darbo dalys* (tema: **02. Žaidėjo kompanionas**).

## Greitas paleidimas (Python 3.10+)

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/run_baseline.py
```

## Struktūra
- `configs/` — metodų konfigūracijos ir atsitiktinės sėklos (`seed`)
- `env/` — simuliacijos dinamika, 5 veiksmai (`stay`, `up`, `down`, `left`, `right`) ir scenarijai
- `metrics/` — 4 privalomų rodiklių skaičiavimas
- `agents/` — 4 metodai (`rule_fsm`, `rollout_search`, `q_learning`, `imitation_dt`)
- `scripts/` — bazinio prototipo, 3 scenarijų palyginimo, patobulinimo (`v1` vs `v2`) ir grafikų skriptai
- `runs/` — išsaugoti eksperimentų rezultatai
- `reports/` — ataskaita (`.docx`), grafikai (`figures/`) ir AI indėlio deklaracija
