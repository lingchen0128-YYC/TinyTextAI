# TinyTextAI 0.2

Egy kis, karakteralapú neurális nyelvi modell grafikus felülettel. Kizárólag szövegfolytatásra készült.

## Főbb jellemzők

- A `DATA` mappából és annak almappáiból beolvassa az összes `.txt` fájlt.
- Magyar ékezetes szövegekkel is működik.
- Karakterbeágyazást és két rejtett rétegű MLP neurális hálózatot használ.
- 32 előző karakterből próbálja megtanulni a következő karaktert.
- Mini-batch tanítás Adam optimalizálóval és gradiensvágással.
- Tanítási és validációs veszteséget mér.
- Checkpointot ment, és a következő indításkor folytatható a tanítás.
- Grafikus felület: adatok áttekintése, tanítás, szövegfolytatás.
- CPU-n is fut; GPU nem szükséges.

## Telepítés Windows alatt

PowerShellben, a projekt mappájában:

```powershell
python -m pip install -r requirements.txt
```

A Tkinter a legtöbb Windowsos Python-telepítés része. Ha a `tkinter` modul hiányzik, a Python telepítőjében engedélyezni kell a Tcl/Tk komponenst.

## Indítás

```powershell
python main.py
```

## Használat

1. Másolj `.txt` fájlokat a `DATA` mappába. Almappákat is használhatsz.
2. Nyisd meg az **Adatok** fület, és frissítsd a listát.
3. A **Tanítás** fülön állítsd be az epochok és lépések számát, majd indítsd el a tanítást.
4. A **Szövegfolytatás** fülön adj meg egy kezdőszöveget, például `Budapest,`.

A modell automatikusan ide menti a checkpointot:

```text
models/tinytext_checkpoint.npz
```

A következő tanításkor, ha a szókészlet nem változott, a program ezt a modellt folytatja. Az **Új modell indítása** jelölőnégyzettel nulláról kezdheted a tanítást.

## Beállítások röviden

- **Epochs:** hány tanítási ciklus fusson.
- **Lépés / epoch:** hány súlyfrissítés történjen egy ciklusban.
- **Batch méret:** hány tanítópéldát dolgozzon fel egyszerre.
- **Tanulási ráta:** a súlyok módosításának mértéke.
- **Temperature:** kisebb értéknél kiszámíthatóbb, nagyobbnál változatosabb a generálás.
- **Top-k:** a következő karakter kiválasztásakor legfeljebb hány legvalószínűbb karakter közül válasszon; 0 esetén nincs top-k szűrés.

## Fontos korlátok

Ez egy kísérleti, kisméretű modell, nem ChatGPT és nem kérdés-válasz rendszer. A modell karakterek közötti statisztikai mintázatokat tanul; a kimenet minősége a tanítóadatoktól és a tanítás mennyiségétől függ. A nagyobb és változatosabb adathalmaz nem feltétlenül jobb, ha sok benne a hibás vagy ismétlődő szöveg.
