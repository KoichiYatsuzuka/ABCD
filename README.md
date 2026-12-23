# ABCD: Analytical Bench for Chemical Data

ABCD is a Python package of classes for handling measurement data. It consists of numeric classes that distinguish physical quantities by type (`Quantity`), arrays of these quantities (`QArray`), a hierarchy of measurement data (`DataSeriese`, `DataArray` and `DataFile`) and subpackages that load the files of each instrument. Data from every instrument share the same hierarchy and are constrained by types, which makes data handling simple, convenient and safe.

測定データを扱うクラス群のパッケージ。
物理量を型で区別する数値クラス(`Quantity`)、その配列(`QArray`)、
測定データの階層(`DataSeriese` → `DataArray` → `DataFile`)と、
測定装置ごとのファイル読み込み用サブパッケージからなる。
どの測定装置のどのデータも同じ階層構造にしつつ型による制限を作ることで、簡易・便利・安全なデータハンドリングを目的としている。

# Abstract/機能概要
With ABCD, code that handles measurement data is quick to write and easy to understand. For example, the following code loads a data file and draws a quick plot.

測定データを取り込んだあと、意味の分かりやすいコードに素早く置き換えることができる。
例として、ある測定データを簡易プロットするコードを以下のように書ける。
```python
import ABCD.electrochemistry as ec
import ABCD.electrochemistry.biologic as bl

cv_file = bl.load_biologic_CV("sample_CV.mpt", reference_electrode=ec.SSCE)
first_cycle: ec.Voltammogram = cv_file[0]               # Extract one Voltammogram
first_cycle_RHE: ec.Voltammogram = first_cycle.convert_potential_reference(ec.RHE(14.0))  # Convert potential value from vs Ag/AgCl to RHE at pH 14
first_cycle_RHE.plot()                                  # Quick plot of the voltammogram
```

This code is equivalent to the following code without ABCD.

これは以下のコードと同じになる。
```python
import matplotlib.pyplot as plt
import pandas as pd

file_path = "sample_CV.mpt"

# The 2nd line of the file states the number of header lines
with open(file_path, encoding="UTF-8") as file:
    lines = file.readlines()
num_header_lines = int(lines[1].split(":")[1])

# Load the table (the last header line holds the column names)
data = pd.read_csv(file_path, sep="\t", skiprows=num_header_lines - 1)

# Extract the first cycle
is_first_cycle = data["cycle number"] == data["cycle number"].iloc[0]
first_cycle = data[is_first_cycle]
potential = first_cycle["Ewe/V"]          # V vs. Ag/AgCl
current = first_cycle["<I>/mA"] / 1000    # Convert mA to A

# Convert the potential from Ag/AgCl to RHE at pH 14
E_AgCl = 0.2              # Ag/AgCl electrode, V vs. SHE
E_RHE = -0.059 * 14.0     # RHE at pH 14, V vs. SHE
potential_RHE = potential + E_AgCl - E_RHE

# Quick plot of the voltammogram
fig = plt.figure(figsize=(4, 3))
ax = fig.add_axes((0.2, 0.2, 0.7, 0.7))
ax.plot(potential_RHE, current)
ax.set_xlabel("Potential")
ax.set_ylabel("Current")
```

# Installation / インストール方法

ABCD requires Python 3.12 or later and [Git](https://git-scm.com/). The following command installs ABCD from GitHub together with the packages it depends on (numpy, pandas, matplotlib, scipy and xarray).

Python 3.12 以降と [Git](https://git-scm.com/) が必要。
次のコマンドで、依存パッケージ(numpy, pandas, matplotlib, scipy, xarray)とともに GitHub からインストールできる。

```
python -m pip install git+https://github.com/KoichiYatsuzuka/ABCD
```

To update to the latest version, uninstall ABCD first and install it again. `pip install --upgrade` does not replace the installed files if the version number is unchanged.

最新版に更新するには、一度アンインストールしてから入れ直す。
版番号が変わっていない場合、`pip install --upgrade` では中身が更新されない。

```
python -m pip uninstall -y ABCD
python -m pip install git+https://github.com/KoichiYatsuzuka/ABCD
```

To edit the source code while using it, clone the repository and install it in editable mode. Changes to the code then take effect without reinstalling.

ソースコードを編集しながら使う場合は、クローンしたリポジトリを編集可能モードでインストールする。
コードの変更は、入れ直さなくても反映される。

```
git clone https://github.com/KoichiYatsuzuka/ABCD
python -m pip install -e ./ABCD
```


# Technical Information / 技術的情報
## Data Hierarchy / データ階層
All measurement data have the structure shown below. In practice, concrete subclasses of these classes make up the structure.

どの測定データも以下のようなデータ構造を持つ。
実際には、以下のオブジェクトの具象クラスを使った構造となる
```
DataFile
  └─ DataArray[T]        (T is a subclass of DataSeriese)
       └─ DataSeriese    (holds a QArray for each of the x and y series)
```

The type arguments of `DataSeriese` are the quantity types of the elements in the x and y series, as in `Voltammogram = DataSeriese[Potential, Current]`. `DataSeriese` is a frozen dataclass. Its main methods are `to_data_frame`, `from_data_frame`, `to_csv`, `slice` and `plot`.

`DataSeriese` の型引数には x/y 系列の要素となる物理量型を指定する
(例: `Voltammogram = DataSeriese[Potential, Current]`)。
`DataSeriese` は frozen な dataclass で、主なメソッドは
`to_data_frame`, `from_data_frame`, `to_csv`, `slice`, `plot`。

### Example: BioLogic CV file / 例: BioLogic の CV ファイル

`biologic.load_biologic_CV` loads a CV text file, splits it into one `Voltammogram` per cycle and returns the following structure.

`biologic.load_biologic_CV` で CV のテキストファイルを読み込むと、
サイクルごとに 1 つの `Voltammogram` に分けて次の構造で返す。

```
BioLogicVoltammogramData                  (DataFile[Voltammogram])
  ├─ _file_path   : str                   path of the loaded file
  └─ _data        : DataArray[Voltammogram]
       ├─ [0] Voltammogram                1st cycle (DataSeriese[Potential, Current])
       │    ├─ _data_name   : str               data name (file name by default)
       │    ├─ _potential   : PotentialArray    = QArray[Potential]  potential [V]   ← x
       │    ├─ _current     : CurrentArray      (QArray[Current])    current [A]     ← y
       │    ├─ _time        : TimeArray         = QArray[Time]       time [s]
       │    ├─ _RE          : Optional[ReferenceElectrode]           reference electrode
       │    └─ _others_data : pd.DataFrame      other columns (e.g. cycle number)
       ├─ [1] Voltammogram                2nd cycle
       └─ ...
```

```python
import ABCD.electrochemistry as ec
import ABCD.electrochemistry.biologic as bl

cv_file = bl.load_biologic_CV("sample_CV.mpt", reference_electrode=ec.SSCE)
first_cycle: ec.Voltammogram = cv_file[0]               # Extract one Voltammogram
potential_array: ec.PotentialArray = first_cycle.x      # x series of the voltammogram (= first_cycle.potential)
current_array: ec.CurrentArray = first_cycle.y          # y series of the voltammogram (= first_cycle.current)
first_potential: ec.Potential = potential_array[0]      # Each element is a Potential (branded float)
first_cycle.plot()                                      # Quick plot of the voltammogram
```

### Example: Shimadzu UV-vis spectrum file / 例: 島津 UV-vis のスペクトルファイル

`Shimadzu.load_spectrum_data` loads a CSV file with wavelengths in the first column and the absorbance of each spectrum in the remaining columns. It creates one `UV_VisSpectrum` per absorbance column and returns the following structure.

`Shimadzu.load_spectrum_data` で CSV(1 列目が波長、2 列目以降が各スペクトルの吸光度)を
読み込むと、吸光度の列ごとに 1 つの `UV_VisSpectrum` に分けて次の構造で返す。

```
ShimadzuSpectra                           (DataFile[UV_VisSpectrum])
  ├─ _file_path   : str                   path of the loaded file
  └─ _data        : DataArray[UV_VisSpectrum]
       ├─ [0] UV_VisSpectrum              spectrum in the 2nd column (DataSeriese[Wavelength, Absorption])
       │    ├─ _data_name   : str               data name (file name)
       │    ├─ _wavelength  : WavelengthArray   = QArray[Wavelength]  wavelength [nm]    ← x
       │    └─ _absorption  : AbsorptionArray   = QArray[Absorption]  absorbance [a.u.]  ← y
       ├─ [1] UV_VisSpectrum              spectrum in the 3rd column
       └─ ...
```

- All spectra share the same `WavelengthArray` (`spectra[0].x is spectra[1].x`).
- `_data_name` is the file name for every spectrum. The column names in the CSV file (sample names) are not kept.

<!-- -->

- 全スペクトルが同じ `WavelengthArray` を共有する(`spectra[0].x is spectra[1].x`)。
- `_data_name` はどのスペクトルもファイル名で、CSV の列名(試料名)は保持されない。

```python
import ABCD.UV_vis as uv
import ABCD.UV_vis.Shimadzu as shimadzu

spectra_file: shimadzu.ShimadzuSpectra = shimadzu.load_spectrum_data("sample_UV.csv")
first_spectrum: uv.UV_VisSpectrum = spectra_file[0]          # Select one spectrum
wavelength_array: uv.WavelengthArray = first_spectrum.x      # x series of the UV-vis spectrum (= first_spectrum.wavelength)
absorption_array: uv.AbsorptionArray = first_spectrum.y      # y series of the UV-vis spectrum (= first_spectrum.absorption)
first_wavelength: uv.Wavelength = wavelength_array[0]        # Each element is a Wavelength (branded float)
first_spectrum.plot()                                        # Quick plot of the absorption spectrum
```

## Base Classes / 基本クラス

| File | Class | Role |
|---|---|---|
| `quantity.py` | `QuantityBase` | Common abstract base of the quantity types |
| | `Quantity` | Real-valued quantity (branded `float`) |
| | `ComplexQuantity` | Complex-valued quantity (branded `complex`) |
| `quantity_array.py` | `QArray` | Array of quantities (subclass of `np.ndarray`) |
| `data_object.py` | `DataSeriese` | Abstract base of data with x and y series |
| | `DataArray` | Array of `DataSeriese` objects |
| | `DataFile` | Abstract base of files that hold a `DataArray` |

| ファイル | クラス | 役割 |
|---|---|---|
| `quantity.py` | `QuantityBase` | 物理量型の共通抽象基底 |
| | `Quantity` | 実数の物理量(`float` のブランド型) |
| | `ComplexQuantity` | 複素数の物理量(`complex` のブランド型) |
| `quantity_array.py` | `QArray` | 物理量の配列(`np.ndarray` のサブクラス) |
| `data_object.py` | `DataSeriese` | x/y 系列を持つデータの抽象基底 |
| | `DataArray` | `DataSeriese` を並べた配列 |
| | `DataFile` | `DataArray` を持つファイルの抽象基底 |

`common.py` contains functions that process file names and the quantity types for time, `Time` and `TimeArray`.

`common.py` にはファイル名の処理関数、時間の物理量型 `Time` / `TimeArray` がある。

### Quantity: branded float / ブランド付き float

`Quantity` inherits directly from `float`, so its values can be passed to numpy, matplotlib and pandas without a cast. The type name (such as `Potential` or `Current`) identifies the kind of quantity.

`Quantity` は `float` を直接継承するため、numpy / matplotlib / pandas へ
キャストなしで渡せる。物理量の種類は型名(`Potential`, `Current` など)で区別する。

Arithmetic operations determine the type of the result as follows:

| Operation | Type of the result |
|---|---|
| `+ -` between the same type | Same type |
| `* /` between the same type | Same type (`complex` for `/` of `ComplexQuantity`) |
| `* /` with an `int` or `float` scalar | Same type |
| Any operation between different quantities | `float` |
| Operations that change the dimension, such as scalar / Quantity and `**` | `float` (or `complex`) |

演算の型伝播規則:

| 演算 | 結果の型 |
|---|---|
| 同じ型同士の `+ -` | 同じ型を保つ |
| 同じ型同士の `* /` | 同じ型を保つ(`ComplexQuantity` の `/` は `complex`) |
| `int` / `float` スカラーとの `* /` | 同じ型を保つ |
| 異なる物理量が絡む演算 | `float` |
| スカラー / Quantity、`**` など次元が変わる演算 | `float`(または `complex`) |

Comparison operators accept only the same type, `int` or `float`. Comparing different quantities raises a `TypeError`.

比較演算子は同じ型同士と `int` / `float` との比較だけを許し、
異なる物理量同士の比較は `TypeError` を投げる。

### QArray: array of quantities / 物理量の配列

Subscripting, as in `QArray[Potential]`, creates a specialized class at runtime. An alias such as `PotentialArray = QArray[Potential]` is also a real class, so it works with `isinstance` and can be inherited from.

`QArray[Potential]` と添字を付けると、特殊化したクラスが実行時に生成される。
`PotentialArray = QArray[Potential]` のような別名も本物のクラスなので、
`isinstance` や継承に使える。

- The data are stored as a `float64` ndarray, or `complex128` if the innermost type is a `ComplexQuantity`.
- Nesting expresses multiple dimensions. `QArray[QArray[Potential]]` is two-dimensional.
- Extracting an element returns it wrapped in the innermost quantity type.
- Ufuncs determine the type of the result by the same rules as `Quantity`. Other numpy functions, such as `np.concatenate`, return a plain ndarray.

<!-- -->

- 実体は `float64`(葉が `ComplexQuantity` なら `complex128`)の ndarray。
- 多次元は入れ子で表す。`QArray[QArray[Potential]]` は 2 次元。
- 要素を取り出すと、葉の物理量型に包まれて返る。
- ufunc の型伝播は `Quantity` の規則と同じ形。
  ufunc 以外の numpy API(`np.concatenate` など)は素の ndarray を返す。


## Subpackages for Each Instrument / 測定装置ごとのサブパッケージ

| Subpackage | Quantity types / data series | Supported instruments and files |
|---|---|---|
| `electrochemistry` | `Potential`, `Current`, `Resistance`, `Impedance`, `Frequency`, etc. / `Voltammogram`, `EIS`, `ChronoAmperogram`, `ChronoPotentiogram` | BioLogic (`biologic.py`) |
| `Raman` | `Wavenumber`, `RammanIntensity` / `RamanSpectrum` | Nanophoton, JASCO |
| `UV_vis` | `Wavelength`, `Absorption` / `UV_VisSpectrum` | Shimadzu, SIS OWG |
| `XAS` | `PhotonEnergy`, `ChiMu`, `Distance`, etc. / `XAS`, `InversedEXAFS` | Athena, SPring-8 BL14B2 |
| `XRD` | `Theta`, `DiffractionIntensity` / `XRDPattern` | Rigaku SmartLab, Ultima, ICDD cards |
| `photoelectron` | `PhotoelectronEnergy`, `PhotoelectronIntensity` / `PhotoelectronSpectrum` | ULVAC-PHI VersaProbe (JEOL is not implemented yet) |

| サブパッケージ | 物理量型・データ系列 | 対応する装置・ファイル |
|---|---|---|
| `electrochemistry` | `Potential`, `Current`, `Resistance`, `Impedance`, `Frequency` など / `Voltammogram`, `EIS`, `ChronoAmperogram`, `ChronoPotentiogram` | BioLogic(`biologic.py`) |
| `Raman` | `Wavenumber`, `RammanIntensity` / `RamanSpectrum` | Nanophoton、JASCO |
| `UV_vis` | `Wavelength`, `Absorption` / `UV_VisSpectrum` | Shimadzu、SIS OWG |
| `XAS` | `PhotonEnergy`, `ChiMu`, `Distance` など / `XAS`, `InversedEXAFS` | Athena、SPring-8 BL14B2 |
| `XRD` | `Theta`, `DiffractionIntensity` / `XRDPattern` | Rigaku SmartLab、Ultima、ICDD カード |
| `photoelectron` | `PhotoelectronEnergy`, `PhotoelectronIntensity` / `PhotoelectronSpectrum` | ULVAC-PHI VersaProbe(JEOL は未実装) |

`electrochemistry` also provides reference electrodes (`SHE`, `NHE`, `SSCE`, `RHE(pH)`) and a function that converts potentials between them (`convert_potential_reference`).

`electrochemistry` には参照電極(`SHE`, `NHE`, `SSCE`, `RHE(pH)`)と
電位の参照電極変換(`convert_potential_reference`)もある。

Import each subpackage individually.

サブパッケージは個別に import する。

```python
from ABCD.electrochemistry import biologic
```

> **Note**: Subpackages refer to their parent through `from .. import data_object`, so the top-level `__init__.py` does not import them. Importing them there would cause a circular import.

> **注意**: サブパッケージは `from .. import data_object` で親を参照するため、
> パッケージ直下の `__init__.py` では import していない。
> ここで読み込むと循環 import になる。


## Known Issues / 既知の不具合

In some cases the type inferred by a type checker differs from the type at runtime. For example, Pylance infers `float` for `2.0 * potential`, but the result at runtime is a `Potential`. These differences come from the specifications of type checkers and cannot be fixed in this library. They are recorded in [KNOWN_ISSUES.md](KNOWN_ISSUES.md) (in Japanese).

型チェッカーの仕様に起因し、ライブラリ側で解消できない推論と実行時の型の
食い違い(例: `2.0 * potential` が Pylance では `float`、実行時は `Potential`)を
[KNOWN_ISSUES.md](KNOWN_ISSUES.md) に記録している。
