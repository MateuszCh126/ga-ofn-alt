# Dokumentacja: logika po dodaniu kierunku i opis UI

Ten plik opisuje:
- nowa logike OFN z kierunkiem w obie strony (`->`, `<-`)
- jak liczony jest fitness po zmianach
- co robi kazdy suwak i kazdy guzik w interfejsie


## 1. Co zostalo dodane

Wersja po zmianie obsluguje trapezy OFN skierowane:
- w prawo: `dir = +1` (`->`)
- w lewo: `dir = -1` (`<-`)

Najwazniejsze zmiany:
- gen GA ma teraz postac `[a, b, c, d, dir]`
- target GA tez ma kierunek (`target_direction`)
- fitness liczy roznice ramion z uwzglednieniem kierunku
- mutacja moze odwracac kierunek genu (flip znaku `dir`)
- UI ma przelacznik kierunku targetu (`->` / `<-`)
- w `pyofn` jest nowy konstruktor `trapezoidal_left(a,b,c,d)`


## 2. Reprezentacja genu i OFN

Kazdy gen:
- `a, b, c, d` - parametry trapezu (w kodzie sa porzadkowane rosnaco do `a<=b<=c<=d`)
- `dir` - kierunek (`+1` lub `-1`)

Mapowanie na ramiona OFN:
- dla `dir = +1`:
  - `x_up: a -> b`
  - `x_down: d -> c`
- dla `dir = -1`:
  - `x_up: d -> c`
  - `x_down: b -> a`

Dzieki temu ten sam ksztalt `[a,b,c,d]` z roznym `dir` jest innym OFN i daje inny dystans.


## 3. Matematyka fitness po zmianach

### 3.1. Rownanie roznicy ramion

Dla kazdego genu i kazdego ramienia:
- wyznaczane sa konce ramion (`up0, up1, down0, down1`) dla osobnika i targetu
- roznice sa liniowe po `y in [0,1]`

Postac roznicy:
- `Delta(y) = beta + alpha * y`

gdzie:
- `beta = start_pop - start_target`
- `alpha = (end_pop - start_pop) - (end_target - start_target)`

### 3.2. Calka

Fitness bazuje na analitycznej calce:
- `integral_0^1 |alpha*y + beta| dy`

Kod rozroznia:
- brak zmiany znaku na `[0,1]` (pole trapezu)
- zmiane znaku (dwa trojkaty)

Finalnie:
- liczona jest srednia z dystansu ramienia `up` i `down`
- potem srednia po genach
- mniejsza wartosc = lepiej


## 4. Jak dziala GA krok po kroku

1. Inicjalizacja populacji:
- losowane `a,b,c,d` w granicach `gene_bounds`
- kazdy gen dostaje losowy kierunek `dir in {-1,+1}`

2. W kazdej generacji:
- selekcja turniejowa
- krzyzowanie jednorodne na poziomie calych genow
- mutacja:
  - `a,b,c,d`: szum gaussowski + clip do granic + sort
  - `dir`: flip znaku z prawdopodobienstwem `mutation_rate`
- elityzm (najlepsi przechodza bez zmian)
- ewaluacja nowej populacji przez fitness

3. Statystyki:
- `best`, `mean`, historia i snapshoty do heatmapy


## 5. Target i kierunek w UI

Target ma teraz dwa skladniki:
- ksztalt: `a,b,c,d`
- kierunek: `->` lub `<-`

Wazne:
- `a,b,c,d` sa zawsze sortowane rosnaco w logice
- kierunek jest niezalezny od sortowania i przechowywany osobno


## 6. Opis wszystkich suwakow (lewy panel)

### CHROMOSOM

1. `Liczba genow` (`s_genes`)
- zakres: `2..50`
- zmienia liczbe genow w jednym osobniku (`n_genes`)
- wiecej genow = wiekszy problem i wolniejsze obliczenia

2. `Zakres min` (`s_blo`)
- domyslnie dolna granica losowania parametrow genu
- razem z `Zakres max` ustala `gene_bounds`

3. `Zakres max` (`s_bhi`)
- domyslna gorna granica losowania parametrow genu
- jesli `max <= min`, kod wymusza `max = min + 1`

### POPULACJA

4. `Rozmiar populacji` (`s_pop`)
- zakres: `10..1000`
- liczba osobnikow (`pop_size`)
- wieksza populacja: zwykle lepsza eksploracja, ale wolniej

5. `Liczba pokolen` (`s_gen`)
- zakres: `10..2000`
- ile generacji wykona GA (`n_generations`)

### OPERATORY GA

6. `Mut. rate` (`s_mut`)
- zakres: `0..0.5`
- prawdopodobienstwo mutacji elementu
- dotyczy tez flipu kierunku `dir`

7. `Mut. sigma` (`s_sigma`)
- zakres: `0.01..2.0`
- sila szumu gaussowskiego dla `a,b,c,d`

8. `Cross. rate` (`s_cross`)
- zakres: `0..1`
- prawdopodobienstwo krzyzowania pary rodzicow

9. `Turniej k` (`s_tour`)
- zakres: `2..10`
- rozmiar turnieju w selekcji
- wieksze `k` = mocniejsza presja selekcyjna

10. `Elityzm n` (`s_elite`)
- zakres: `0..20`
- ilu najlepszych przechodzi bez modyfikacji do nastepnej generacji

### WYSWIETLANIE

11. `Odswiez co N gen.` (`s_refresh`)
- zakres: `1..50`
- co ile generacji UI odswieza wykresy i status
- mniejsza wartosc = czestszy refresh, wiekszy narzut GUI

### TARGET OFN (trapezoid)

12. `a (lewy nosnik)` (`s_ta`)
13. `b (plateau lewy)` (`s_tb`)
14. `c (plateau prawy)` (`s_tc`)
15. `d (prawy nosnik)` (`s_td`)
- zakres kazdego: `0..10`
- ustawia ksztalt targetu
- podczas ruszania suwakiem odswieza sie mini podglad
- wartosci i tak sa sortowane do rosnacej kolejnosci


## 7. Opis przyciskow i kontrolek (UI)

### Header

1. `X` (prawy gorny rog)
- zamyka aplikacje
- zatrzymuje dzialajacy algorytm przed wyjsciem

### Target kierunek

2. `->` (Radiobutton)
- ustawia `target_direction = +1`
- podglad targetu od razu pokazuje kierunek w prawo

3. `<-` (Radiobutton)
- ustawia `target_direction = -1`
- podglad targetu od razu pokazuje kierunek w lewo

### Glowne przyciski panelu lewego

4. `Zastosuj nowy cel`
- dziala na aktywnym obiekcie GA (`update_target(...)`)
- zmienia target w trakcie pracy bez restartu populacji
- uwzglednia i `a,b,c,d`, i kierunek
- gdy GA nie istnieje (np. przed pierwszym START), przycisk nic nie robi

5. `START`
- buduje nowa konfiguracje z suwakow
- tworzy nowa instancje GA
- startuje watkowo obliczenia

6. `STOP`
- zatrzymuje biezacy run
- nie usuwa wynikow z wykresow

7. `RESET`
- zatrzymuje run
- czyci wykresy/statystyki w UI
- resetuje widok heatmapy

### Panel "Przebieg ewolucji" (heatmapa)

8. Heatmapa i profil
- panel pokazuje heatmape dopasowania populacji w czasie
- prawa czesc to profil rozkladu fitness dla wybranej generacji


## 8. Co zmienia sie od razu, a co dopiero po START

Zmiany aktywne od razu:
- suwaki targetu `a,b,c,d` + radiobutton kierunku: odswiezaja mini podglad
- klik `Zastosuj nowy cel`: zmienia target aktualnego GA od razu

Zmiany brane przy nastepnym uruchomieniu `START`:
- liczba genow
- zakres min/max
- rozmiar populacji
- liczba pokolen
- mutacja/crossover/turniej/elityzm
- odswiezanie co N generacji


## 9. Wykresy i status - co pokazuja

1. `Historia Fitness`
- linia `Best`: najlepszy osobnik w danej generacji
- linia `Mean`: srednia populacji

2. `Geny najlepszego osobnika`
- rysuje wszystkie OFN z najlepszego chromosomu
- w opisie widac tez kierunek pierwszego genu (`dir=->` lub `dir=<-`)

3. `Cel vs Najlepszy gen`
- target kontra gen o najmniejszym dystansie do targetu
- podpis pokazuje indeks genu, dystans i kierunek

4. Status bar
- `GEN` - numer generacji / max
- `BEST` - najlepszy fitness
- `MEAN` - sredni fitness
- `DIV` - roznorodnosc populacji
- `SPEED` - predkosc generacji
- `STATE` - stan pracy (`Dziala`, `Zatrzymany`, `Zakonczono`)


## 10. Krotkie podsumowanie praktyczne

Po zmianie:
- nie ma juz wymuszenia jednego kierunku OFN
- kierunek jest pelnym parametrem optymalizacji
- matematyka fitness rozroznia ten sam ksztalt z roznym kierunkiem
- UI pozwala ustawic i natychmiast zobaczyc target `->` albo `<-`
