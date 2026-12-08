# DefectDecision-RL
Symulacja przemysłowej kontroli jakości z wykorzystaniem algorytmu Q-learning do optymalizacji decyzji dotyczących inspekcji produktów.

## Trening z własnymi parametrami

Uruchom trening z ustawieniami bazowymi albo zmień wybrany parametr w PowerShellu.

```powershell
python experiments\train_q_learning.py
python experiments\train_q_learning.py --reward-accept-defective -20
python experiments\train_q_learning.py --help
```

Skrypt stosuje tę samą konfigurację środowiska w treningu i ewaluacji na osobnych partiach. Opcje obejmują nagrody za decyzje, koszt inspekcji, budżet, rozmiar partii, prawdopodobieństwa błędu skanerów oraz parametry Q-learningu. Prawdopodobieństwa podaje się jako ułamki, np. `--basic-error 0.40` oznacza 40% szans na błąd pomiaru każdej cechy.

## Porównanie kar za przepuszczenie wadliwej płytki

```powershell
python experiments\compare_reward_penalties.py
```

Skrypt porównuje kary −12, −20 i −30. Dla każdej kary wykonuje pięć treningów po 2000 partii i sprawdza każdą wyuczoną strategię na tych samych 200 partiach testowych. Zapisuje wyniki poszczególnych treningów i podsumowanie w plikach `reward_penalty_runs.csv` oraz `reward_penalty_summary.csv`. Surowe nagrody w CSV są obliczane według funkcji nagrody danego wariantu. Do porównania wariantów służą odsetki błędów i liczba inspekcji.
