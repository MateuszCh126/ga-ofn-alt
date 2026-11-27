# OFN Genetic Algorithm Explorer

Desktopowa aplikacja do optymalizacji **trapezoidalnych OFN** (Skierowanych Liczb Rozmytych)
algorytmem genetycznym, z podglądem ewolucji na żywo.

## Wymagania

```bash
pip install numpy matplotlib
# Linux: sudo apt-get install python3-tk
# Windows/macOS: tkinter zwykle jest wbudowany w Python
```

## Uruchomienie

```bash
python run.py
# albo:
python app.py
```

## Co robi aplikacja

- Buduje populację chromosomów OFN i ewoluuje je w kierunku zadanego celu.
- Cel to trapezoid OFN z parametrami `a,b,c,d` oraz kierunkiem (`->` / `<-`).
- Fitness to analityczna odległość Hamminga liczona bez dyskretyzacji po osi `y`.
- GUI pokazuje postęp dopasowania, najlepszy osobnik oraz heatmapę całej populacji.

## Reprezentacja danych

- Gen: `[a, b, c, d, dir]`
- Chromosom: `(n_genes, 5)`
- Populacja: `(pop_size, n_genes, 5)`
- `dir`: `+1` (kierunek w prawo), `-1` (kierunek w lewo)

Parametry `a,b,c,d` są po mutacji sortowane (`a <= b <= c <= d`), a kierunek może
zmieniać znak niezależnie.

## Panel sterowania (lewy)

- `Chromosom`: liczba genów i zakres wartości.
- `Populacja`: liczba osobników i pokoleń.
- `Operatory GA`: mutacja, krzyżowanie, turniej, elityzm.
- `Target OFN (trapezoid)`: suwaki `a,b,c,d` + wybór kierunku.
- `Zastosuj nowy cel`: hot-swap celu w trakcie działania.

## Wykresy (prawy)

- `Historia Fitness`: best/mean w funkcji generacji.
- `Geny najlepszego osobnika`: wszystkie OFN najlepszego chromosomu.
- `Cel vs Najlepszy gen`: porównanie targetu i najlepszego genu.
- `Przebieg ewolucji`: heatmapa rankingu fitness dla każdej generacji + profil wybranej generacji.

## Wielowątkowość

- Wątek worker: liczy kolejne generacje i wrzuca snapshoty do kolejki.
- Wątek GUI (Tkinter): cyklicznie odbiera dane z kolejki (`_poll`) i aktualizuje wykresy.
- Finalizacja runu odbywa się po stronie GUI (bez wywołań Tkinter z workera).

## API eksportu z `ga_core.py`

```python
from ga_core import OFNGeneticAlgorithm, GAConfig

cfg = GAConfig(
    n_genes=10,
    pop_size=200,
    n_generations=300,
    target_a=2.0,
    target_b=4.0,
    target_c=6.0,
    target_d=8.0,
    target_direction=1,  # 1 = ->, -1 = <-
)

ga = OFNGeneticAlgorithm(cfg)
stats = ga.run()

best_params = ga.best_as_params()   # (n_genes, 5) => [a,b,c,d,dir]
best_ofns = ga.best_as_ofns(n=256)  # lista pyofn.OFN
print(stats.best_fitness)
```

## Pliki

```text
ga_core.py   # silnik GA (wektoryzowany NumPy)
app.py       # GUI tkinter + matplotlib
run.py       # launcher + check zależności
pyofn/       # biblioteka OFN
```
