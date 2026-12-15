# ABCD: Analytical Bench for Chemical Data

測定データを扱うクラス群のパッケージ。
物理量を型で区別する数値クラス(`Quantity`)、その配列(`QArray`)、
測定データの階層(`DataSeriese` → `DataArray` → `DataFile`)と、
測定装置ごとのファイル読み込み用サブパッケージからなる。
どの測定装置のどのデータも同じ階層構造にしつつ型による制限を作ることで、簡易・便利・安全なデータハンドリングを目的としている。


# 技術的情報
## データ階層
どの測定データも以下のようなデータ構造を持つ。
実際には、以下のオブジェクトの具象クラスを使った構造となる
```
DataFile
  └─ DataArray[T]        (T は DataSeriese のサブクラス)
       └─ DataSeriese    (x/y 系列に QArray を持つ)
```

`DataSeriese` の型引数には x/y 系列の要素となる物理量型を指定する
(例: `Voltammogram = DataSeriese[Potential, Current]`)。
`DataSeriese` は frozen な dataclass で、主なメソッドは
`to_data_frame`, `from_data_frame`, `to_csv`, `slice`, `plot`。

### 例: BioLogic の CV ファイル

`biologic.load_biologic_CV` で CV のテキストファイルを読み込むと、
サイクルごとに 1 つの `Voltammogram` に分けて次の構造で返す。

```
BioLogicVoltammogramData                  (DataFile[Voltammogram])
  ├─ _file_path   : str                   読み込んだファイルのパス
  └─ _data        : DataArray[Voltammogram]
       ├─ [0] Voltammogram                1 サイクル目 (DataSeriese[Potential, Current])
       │    ├─ _data_name   : str               データ名(既定はファイル名)
       │    ├─ _potential   : PotentialArray    = QArray[Potential]  電位 [V]   ← x
       │    ├─ _current     : CurrentArray      (QArray[Current])    電流 [A]   ← y
       │    ├─ _time        : TimeArray         = QArray[Time]       時間 [s]
       │    ├─ _RE          : Optional[ReferenceElectrode]           参照電極
       │    └─ _others_data : pd.DataFrame      その他の列(cycle number など)
       ├─ [1] Voltammogram                2 サイクル目
       └─ ...
```

```python
import ABCD.electrochemistry as ec
import ABCD.electrochemistry.biologic as bl

cv_file = bl.load_biologic_CV("sample_CV.mpt", reference_electrode=ec.SSCE)
first_cycle: ec.Voltammogram = cv_file[0]               # Voltammogram を抽出
potential_array: ec.PotentialArray = first_cycle.x      # ボルタモグラムの x 系列 (= first_cycle.potential)
current_array: ec.CurrentArray = first_cycle.y          # ボルタモグラムの y 系列 (= first_cycle.current)
first_potential: ec.Potential = potential_array[0]      # 要素は Potential (float のブランド型)
first_cycle.plot()                                      # ボルタモグラムの簡易プロット
```

### 例: 島津 UV-vis のスペクトルファイル

`Shimadzu.load_spectrum_data` で CSV(1 列目が波長、2 列目以降が各スペクトルの吸光度)を
読み込むと、吸光度の列ごとに 1 つの `UV_VisSpectrum` に分けて次の構造で返す。

```
ShimadzuSpectra                           (DataFile[UV_VisSpectrum])
  ├─ _file_path   : str                   読み込んだファイルのパス
  └─ _data        : DataArray[UV_VisSpectrum]
       ├─ [0] UV_VisSpectrum              2 列目のスペクトル (DataSeriese[Wavelength, Absorption])
       │    ├─ _data_name   : str               データ名(ファイル名)
       │    ├─ _wavelength  : WavelengthArray   = QArray[Wavelength]  波長 [nm]   ← x
       │    └─ _absorption  : AbsorptionArray   = QArray[Absorption]  吸光度 [a.u.] ← y
       ├─ [1] UV_VisSpectrum              3 列目のスペクトル
       └─ ...
```

- 全スペクトルが同じ `WavelengthArray` を共有する(`spectra[0].x is spectra[1].x`)。
- `_data_name` はどのスペクトルもファイル名で、CSV の列名(試料名)は保持されない。

```python
import ABCD.UV_vis as uv
import ABCD.UV_vis.Shimadzu as shimadzu

spectra_file: shimadzu.ShimadzuSpectra = shimadzu.load_spectrum_data("sample_UV.csv")
first_spectrum: uv.UV_VisSpectrum = spectra_file[0]          # スペクトルを一つ選択
wavelength_array: uv.WavelengthArray = first_spectrum.x      # UV-vis スペクトルの x 系列 (= first_spectrum.wavelength)
absorption_array: uv.AbsorptionArray = first_spectrum.y      # UV-vis スペクトルの y 系列 (= first_spectrum.absorption)
first_wavelength: uv.Wavelength = wavelength_array[0]        # 要素は Wavelength (float のブランド型)
first_spectrum.plot()                                        # 吸収スペクトルの簡易プロット
```

## 基本クラス



| ファイル | クラス | 役割 |
|---|---|---|
| `quantity.py` | `QuantityBase` | 物理量型の共通抽象基底 |
| | `Quantity` | 実数の物理量(`float` のブランド型) |
| | `ComplexQuantity` | 複素数の物理量(`complex` のブランド型) |
| `quantity_array.py` | `QArray` | 物理量の配列(`np.ndarray` のサブクラス) |
| `data_object.py` | `DataSeriese` | x/y 系列を持つデータの抽象基底 |
| | `DataArray` | `DataSeriese` を並べた配列 |
| | `DataFile` | `DataArray` を持つファイルの抽象基底 |

`common.py` にはファイル名の処理関数、時間の物理量型 `Time` / `TimeArray` がある。

### Quantity: ブランド付き float

`Quantity` は `float` を直接継承するため、numpy / matplotlib / pandas へ
キャストなしで渡せる。物理量の種類は型名(`Potential`, `Current` など)で区別する。

演算の型伝播規則:

| 演算 | 結果の型 |
|---|---|
| 同じ型同士の `+ -` | 同じ型を保つ |
| 同じ型同士の `* /` | 同じ型を保つ(`ComplexQuantity` の `/` は `complex`) |
| `int` / `float` スカラーとの `* /` | 同じ型を保つ |
| 異なる物理量が絡む演算 | `float` |
| スカラー / Quantity、`**` など次元が変わる演算 | `float`(または `complex`) |

比較演算子は同じ型同士と `int` / `float` との比較だけを許し、
異なる物理量同士の比較は `TypeError` を投げる。

### QArray: 物理量の配列

`QArray[Potential]` と添字を付けると、特殊化したクラスが実行時に生成される。
`PotentialArray = QArray[Potential]` のような別名も本物のクラスなので、
`isinstance` や継承に使える。

- 実体は `float64`(葉が `ComplexQuantity` なら `complex128`)の ndarray。
- 多次元は入れ子で表す。`QArray[QArray[Potential]]` は 2 次元。
- 要素を取り出すと、葉の物理量型に包まれて返る。
- ufunc の型伝播は `Quantity` の規則と同じ形。
  ufunc 以外の numpy API(`np.concatenate` など)は素の ndarray を返す。


## 測定装置ごとのサブパッケージ

| サブパッケージ | 物理量型・データ系列 | 対応する装置・ファイル |
|---|---|---|
| `electrochemistry` | `Potential`, `Current`, `Resistance`, `Impedance`, `Frequency` など / `Voltammogram`, `EIS`, `ChronoAmperogram`, `ChronoPotentiogram` | BioLogic(`biologic.py`)、Resonac(`resonac.py`) |
| `Raman` | `Wavenumber`, `RammanIntensity` / `RamanSpectrum` | Nanophoton、JASCO |
| `UV_vis` | `Wavelength`, `Absorption` / `UV_VisSpectrum` | Shimadzu、SIS OWG |
| `XAS` | `PhotonEnergy`, `ChiMu`, `Distance` など / `XAS`, `InversedEXAFS` | Athena、SPring-8 BL14B2 |
| `XRD` | `Theta`, `DiffractionIntensity` / `XRDPattern` | Rigaku SmartLab、Ultima、ICDD カード |
| `photoelectron` | `PhotoelectronEnergy`, `PhotoelectronIntensity` / `PhotoelectronSpectrum` | ULVAC-PHI VersaProbe(JEOL は未実装) |

`electrochemistry` には参照電極(`SHE`, `NHE`, `SSCE`, `RHE(pH)`)と
電位の参照電極変換(`convert_potential_reference`)もある。

サブパッケージは個別に import する。

```python
from ABCD.electrochemistry import biologic
```

> **注意**: サブパッケージは `from .. import data_object` で親を参照するため、
> パッケージ直下の `__init__.py` では import していない。
> ここで読み込むと循環 import になる。


## 既知の不具合

型チェッカーの仕様に起因し、ライブラリ側で解消できない推論と実行時の型の
食い違い(例: `2.0 * potential` が Pylance では `float`、実行時は `Potential`)を
[KNOWN_ISSUES.md](KNOWN_ISSUES.md) に記録している。
