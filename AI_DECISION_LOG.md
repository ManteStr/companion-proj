# AI sprendimų žurnalas ir indėlio deklaracija

## 1. Komandos nariai ir indėlis
* **Mantė Striogaitė, MKDfs-23:** pradinė projekto struktūra, `env/`, `agents/`, `scripts/` įgyvendinimas, v1 ir v2 eksperimentų paleidimas, pirminis ataskaitos juodraštis.
* **Auksė Puzinevskaitė, MKDfs-23:**  kodo ir CSV rezultatų patikra, `models/` išsaugojimo ir stulpelių pritaikymas `run_improve.py`, AI sprendimų žurnalo parengimas, ataskaitos peržiūra ir sutrumpinimas.

## 2. Svarbiausių AI sprendimų žurnalas

| Nr. | Ką pavedėme AI | Ką AI pasiūlė | Kaip patikrinome (įskaitant nepriklausomą patikrą) | Ką priėmėme / pakeitėme ir kodėl |
| :--- | :--- | :--- | :--- | :--- |
| 1 | Padedi sukurti `rollout_search` veiksmų sekų vertinimą ir v2 kliūčių artumo baudą. | Vektorizuoti `horizon` sekų skaičiavimą su `NumPy` ir pridėti `proximity_margin` bei `proximity_penalty` prie atstumo juostos įverčio. | Nepriklausomai patikrinome vieną žingsnį rankiniu būdu: kai atstumas iki kliūties mažesnis nei `hard_limit`, skiriama didesnė bauda, o esant `desired_band` `[2.0, 4.5]` zonoje – teigiamas įvertis. | Priėmėme vektorizuotą skaičiavimą ir v2 baudas, nes tai leido padidinti horizontą iki `H=5` ir pagerino `new_obstacles` rezultatą. |
| 2 | Padedi sukurti `q_learning` būsenų diskretizavimą ir mokymo atnaujinimo logiką. | Suskaidyti santykinį atstumą, `rel_x`, `rel_y` ir kliūties atstumą į intervalus (`digitize`), pridėti `collision_penalty` ir `near_obs_penalty`. | Patikrinome paleidžiant mokymą ir stebint `collisions_per_episode` bei `desired_band_pct` pokytį iš v1 į v2. | Priėmėme v2 diskretizavimą ir baudas – susidūrimų `sharp_turns` scenarijuje sumažėjo nuo 3 iki 0. |
| 3 | Padedi sukurti `imitation_dt` sprendimų medį pagal `rollout_search` eksperto pavyzdžius. | Naudoti `DecisionTreeClassifier` su požymiais `rel_x`, `rel_y`, `rel_vx`, `rel_vy`, `player_dist`, `obs_dist`, `obs_dy`. | Patikrinome, ar modelis apmokomas su `.fit(...)` ir kaip elgiasi skirtinguose scenarijuose (`slow_player`, `sharp_turns`, `new_obstacles`, `unseen_trap`). | Priėmėme v2 nustatymus (`max_depth=8`, `demo_episodes=50`), bet palikome sąžiningą išvadą, kad `sharp_turns` tikslumas nukrito (3.0 %) dėl demonstracijų trūkumo. |


## 3. Atliktos patikros 
1. **Bazinio valdymo (`rule_fsm`) ir nulinės paklaidos / saugumo patikra:** paleistas `python -m scripts.run_baseline` ir patikrinta, kad `rule_fsm` veikia be klaidų ir fiksuoja `0.0` susidūrimų per epizodą.
2. **Veiksmų ir scenarijų ribų patikra:** patikrinta, kad visi 4 metodai grąžina vieną iš 5 bendrų veiksmų (`0..4`) ir kad `unseen_trap` sukuria siaurą kliūčių darinį, kuriame agentai gali strigti ar prarasti taikinį (`lost_time_s > 0`).
3. **Atkuriamumo ir išsaugotų modelių patikra:** paleidus `python -m scripts.run_improve`, patvirtinta, kad sugeneruojami failai `models/q_learning_v2.pkl`, `models/imitation_dt_v2.pkl` ir `runs/compare_v2.csv`.