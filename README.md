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

## Porównanie budżetów dodatkowych inspekcji

```powershell
python experiments\compare_inspection_budgets.py
```

Skrypt porównuje limity 0, 2, 4, 6 i 10 dodatkowych kontroli na partię. Zmienia wyłącznie limit, używa tych samych pięciu ziaren treningowych i sprawdza wszystkie strategie na wspólnych 200 partiach testowych. Wyniki zapisuje w `results/inspection_budget_runs.csv` i `results/inspection_budget_summary.csv`.

## Porównanie dokładności skanera podstawowego

```powershell
python experiments\compare_scanner_accuracy.py
```

Skrypt porównuje prawdopodobieństwa błędu skanera podstawowego wynoszące 10%, 25% i 40% na pojedynczą cechę. Skaner szczegółowy ma w każdym wariancie 5% błędu na cechę. Każdy wariant obejmuje pięć treningów po 2000 partii i wspólny zestaw 200 partii testowych. Wyniki zapisuje w `results/scanner_accuracy_runs.csv` i `results/scanner_accuracy_summary.csv`.

## Wpływ kolejności płytek

```powershell
python experiments\compare_plate_orders.py
```

Skrypt uruchamia pięć treningów na zwykłej kolejności. Każdą wyuczoną strategię ocenia na 200 partiach w czterech układach: wyjściowym, odwróconym, od wysokiego ryzyka i od niskiego ryzyka. Przy sortowaniu używa kategorii ryzyka ze skanu podstawowego. Każda płytka zachowuje oba wylosowane odczyty. Kolumna `mean_absolute_reward_change` podaje średnią bezwzględną zmianę nagrody dla tych samych partii względem kolejności wyjściowej. Wyniki są w `results/plate_order_runs.csv` i `results/plate_order_summary.csv`.

## Strojenie hiperparametrów Q-learningu

```powershell
python experiments\compare_hyperparameters.py
```

Skrypt porównuje dziewięć konfiguracji. Względem bazowej zmienia po jednym ustawieniu: `alpha`, `gamma`, końcowe `epsilon` albo liczbę epizodów. Harmonogram `epsilon` zachowuje stałe wartości początkową i końcową w wariantach z różną długością treningu, więc ten sam spadek rozkłada się na różną liczbę epizodów. Każda konfiguracja korzysta z pięciu ziaren treningowych. Średnia nagroda na zbiorze walidacyjnym decyduje o wyborze wariantu. W teście na osobnych partiach sprawdzane są ustawienia bazowe i wybrane. Wyniki są w `results/hyperparameter_tuning_runs.csv` i `results/hyperparameter_tuning_summary.csv`.

## Wykresy dodatkowych eksperymentów

```powershell
python experiments\plot_extended_results.py
```

Skrypt korzysta z Matplotlib i zapisanych podsumowań CSV. Tworzy w `report/figures/` trzy rysunki: wpływ ustawień środowiska, wpływ kolejności płytek oraz strojenie hiperparametrów. Rysunki można odtworzyć bez ponownego treningu.
