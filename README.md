# DefectDecision-RL
Symulacja przemysłowej kontroli jakości z wykorzystaniem algorytmu Q-learning do optymalizacji decyzji dotyczących inspekcji produktów.

## Okno symulatora

W PowerShellu, w folderze projektu, zainstaluj zależności i uruchom program w Pythonie 3.12.

```powershell
py -3.12 -m pip install -r requirements.txt
py -3.12 experiments\visualize_agent.py
```

Po otwarciu okna rusza domyślny trening na 2000 partiach. Postęp jest widoczny w **Ustawieniach**, a po ukończeniu treningu można rozpocząć pokaz na osobnych partiach. Do szybkiego sprawdzenia okna wystarczy `--episodes 100`. Opcja `--seed 2026` ustawia ziarna początkowej konfiguracji. Program wyprowadza z nich odrębne źródła losowości treningu, ewaluacji i wyboru akcji. W trybie pokazu tablica Q pozostaje stała.

| Zakładka | Co można sprawdzić |
| --- | --- |
| **Symulacja** | Taśma, stan płytki, odczyty skanerów, bieżące Q i szczegóły decyzji. |
| **Statystyki** | Macierz pomyłek, wykres nagród, metryki, pełna historia z filtrem i powtórka partii. |
| **Porównanie agentów** | Wyniki wybranych strategii na bieżącej partii albo wspólnym zestawie nowych partii. |
| **Ustawienia** | Edycja parametrów środowiska, nagród i treningu, wybór strategii i postęp treningu. |

Podglądy uruchomionej aplikacji: [symulacja](docs/screenshots/symulacja.png), [statystyki](docs/screenshots/statystyki.png), [porównanie](docs/screenshots/porownanie.png), [ustawienia](docs/screenshots/ustawienia.png).

- **A** lub **Włącz automat** uruchamia kolejne akcje do końca partii. Ponowne naciśnięcie **A** lub **Wstrzymaj** zatrzymuje automat. Strzałki **← / →** lub przyciski **− / +** wybierają tempo 0,5×, 1×, 2× lub 4×. Przy tempie 1× jedna akcja przypada na sekundę.
- **Spacja** lub **Następny krok** wstrzymuje automat i wykonuje jedną akcję agenta. Inspekcja ujawnia dodatkowy odczyt i zużywa jednostkę budżetu. Akceptacja i odrzucenie kończą ocenę bieżącej płytki.
- **N** lub **Nowa partia** wstrzymuje automat i rozpoczyna kolejną partię z pełnym budżetem i zerowym wynikiem. W trakcie rozpoczętej partii aplikacja prosi o potwierdzenie.
- **V** włącza lub wyłącza animacje. **P** lub **Pomiń** kończy bieżącą animację. Przycisk **Pełny ekran / Tryb okna** jest dostępny we wszystkich zakładkach. Tryb można przełączać także klawiszem **F8** lub **F11**. **Esc** zamyka bieżący dialog, wraca do trybu okna z pełnego ekranu albo zamyka okno. Rozmiar okna można też zmienić przez przeciągnięcie krawędzi.
- Przy małym oknie **Page Up / Page Down**, kółko myszy lub pasek po prawej przewija zawartość pomiędzy przypiętą nawigacją i sterowaniem. Kółko nad historią przewija wiersze historii. Najechanie kursorem na skróconą wartość pokazuje pełny tekst.
- Panel **Wartości Q** pokazuje ocenę dostępnych akcji dla obecnej obserwacji. Słupki używają wspólnej skali z zerem pośrodku. Akcent wyróżnia wszystkie akcje o najwyższej wartości przed zaokrągleniem. Przy remisie agent losuje spośród nich. **Szczegóły** wstrzymują automat i pokazują obserwacje przed i po ostatniej akcji, wartości Q użyte do wyboru oraz przyznaną nagrodę.
- Rysunek pokazuje rzeczywiste cechy symulowanej płytki. Agent dostaje obserwację środowiska z kategorią ryzyka, wynikiem dodatkowego skanu, jeśli był wykonany, liczbą pozostałych płytek i budżetem.
- Taśma pokazuje kolejkę i przesunięcia płytek po decyzji. Linia skanowania ilustruje odczyt modelu skanera. Odczyty powstają z cech płytek i modelu błędu pomiaru, bez analizy pikseli.

Zakładka **Statystyki** pokazuje macierz pomyłek i metryki po każdej ostatecznej decyzji. Za klasę pozytywną uznajemy wadliwą płytkę, a za pozytywną decyzję jej odrzucenie. Kreska przy metryce oznacza, że brakuje jej mianownika. Wykres nagród uwzględnia także koszty inspekcji, więc aktualizuje się po każdej akcji. Średnia nagroda na rozpatrzoną płytkę dzieli bieżącą sumę punktów przez liczbę zakończonych klasyfikacji.

Pełną historię można filtrować przyciskami i przewijać nad tabelą. Zmiana zakładki zachowuje stan partii. **Powtórz tę partię** przywraca stan losowania partii, skanów i wyborów przy remisie, zachowując wytrenowaną tablicę Q. Dzięki temu można samodzielnie porównać przebieg krokowy i automatyczny na tej samej partii.

W **Ustawieniach** wybierz strategię albo zmień parametry i kliknij **Zastosuj ustawienia**. Kliknij **Wytrenuj agenta**, jeśli nowa konfiguracja środowiska lub treningu wymaga zgodnej polityki Q-learning. Zmiana samego ziarna ewaluacji pozwala użyć istniejącej polityki. Po zmianie warunków niezgodną politykę można zastąpić ponownym treningiem. Agent losowy i heurystyczny mogą działać bez treningu.

W **Porównaniu agentów** włącz wybrane strategie, ustaw liczbę partii i ziarno, a potem uruchom porównanie. **Porównaj bieżącą partię** wykorzystuje jej zapisany stan losowania płytek i skanów. Wynik zachowuje numer badanej partii. Po zmianie formularza lub przejściu do kolejnej partii wynik dotyczący starego wyboru ma oznaczenie **Wynik poprzedniego uruchomienia**. Każda strategia ma własne środowisko i ten sam budżet początkowy. Odczyty przypisane do konkretnej płytki są wspólne, a decyzje mogą ujawniać różną liczbę skanów szczegółowych. W tabeli drugi wiersz z symbolem ±, a na wykresie kreski pokazują odchylenie standardowe **między partiami**, obliczone dla jednej polityki każdej strategii. Uogólnione wnioski warto oprzeć również na eksperymentach z kilkoma niezależnymi treningami.

Symulator korzysta z czterech cech generowanych płytek i uproszczonego modelu błędu skanera. Wizualizacje służą do objaśnienia decyzji. Wyniki opisują to środowisko symulacyjne. Konfiguracje i wytrenowana polityka są przechowywane w pamięci na czas pracy okna.

```powershell
py -3.12 -m pytest -q
```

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
