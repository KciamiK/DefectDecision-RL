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
