# data_handlers の既知の不具合

型チェッカー(Pylance / pyright)の仕様に起因し、ライブラリ側では解消できない不具合の記録。
将来の課題として残す。

記録日: 2026-10-28(Pylance 2026.4.1、pyright 1.1.400、numpy 2.5.4 で確認)

---

## 1. 左辺がスカラーの乗算で、推論される型と実行時の型が食い違う

### 症状

`Potential(Quantity)` と `Impedance(ComplexQuantity)` を例にとる。

| 式 | Pylance の推論 | 実行時の型 |
|---|---|---|
| `2.0 * potential` | `float` | `Potential` |
| `math.pi * potential` | `float` | `Potential` |
| `1j * impedance` | `complex` | `Impedance` |

次の書き方では、推論と実行時の型が一致する。

| 式 | Pylance の推論 | 実行時の型 |
|---|---|---|
| `potential * 2.0` | `Potential` | `Potential` |
| `2 * potential`(int リテラル) | `Potential` | `Potential` |
| `2.0 * impedance` | `Impedance` | `Impedance` |

### 影響

- `v: Potential = 2.0 * potential` が型エラーになる。
- 推論が `float` になるため、実行時に失敗する操作を Pylance が見逃す。
  例えば `(2.0 * potential) < current` は、静的には `float` と `Current` の比較として通るが、
  実行時は `Potential` と `Current` の比較になり `TypeError` が出る。

### 原因

Python の二項演算子には次の規則がある。

> 右辺の型が左辺の型のサブクラスで、反射メソッド(`__rmul__` など)を上書きしている場合は、
> 左辺の `__mul__` より先に右辺の `__rmul__` が呼ばれる。

`Potential` は `float` のサブクラスで `__rmul__` を上書きしているため、`2.0 * potential` は
`Potential.__rmul__` が処理し、`Potential` を返す。`1j * impedance` も同様に `Impedance.__rmul__` が処理する。

pyright はこの規則を実装していない。左辺の `__mul__` が右辺を受け付けるなら、必ずそれを採用する。
`Potential` は `float` の一種なので、標準型定義の `float.__mul__(value: float) -> float` が採用され、
結果は `float` と推論される。Quantity とは無関係な自作クラスでも同じことが起きる、pyright 自体の挙動である
(Pylance 同梱の pyright のコードでも、左辺の `__mul__` が使えない場合にだけ `__rmul__` を試す実装になっている)。

int リテラルが左辺のときは、`int.__mul__` が `float` を受け付けないため pyright が `__rmul__` に進み、
正しく推論される。`2.0 * impedance` も、`float.__mul__` が `complex` を受け付けないため正しく推論される。

### ライブラリ側で直せない理由

- `Quantity` / `ComplexQuantity` の注釈をどう書いても、左辺の `float.__mul__` / `complex.__mul__` が先に採用されるため、推論は変わらない。
- `Quantity` を静的に `float` のサブクラスでなくすれば回避できるが、`float` を受け取る numpy・matplotlib などの API に
  物理量をそのまま渡せなくなり、設計の前提が崩れる。

### 検討して見送った対策

Pylance 同梱の標準型定義(typeshed)の stdlib をコピーし、`float.__mul__` / `complex.__mul__` に
「右辺の `__rmul__` がスカラーを受けて自分の型を返すなら、結果はその型」というオーバーロードを足して、
設定 `python.analysis.typeshedPaths` で読ませると、上の表の食い違いはすべて解消することを確認した。

ただし、このライブラリを使う全員の型チェッカー設定を変える必要があるため、採用しなかった。

### 当面の書き方

- スカラーとの乗算は、スカラーを右辺に置く(`potential * 2.0`)。
- `tests/test_quantity_arithmetic.py` は、`2.0 * potential` について実行時の型だけを検証している。
  この不具合が解消したら、`assert_type` による静的な検証を追加する。

---

## 2. float 型の変数を経由すると、推論と実行時の型が食い違う

### 症状

```python
def scale(potential: Potential, factor: float) -> None:
    result = potential * factor  # Pylance の推論: Potential

scale(Potential(1.0), Current(2.0))  # 実行時の result: float
```

`Current` は `float` の一種なので `factor` に渡せる。このとき `potential * factor` は
「異なる物理量同士の積」として実行時は `float` になるが、静的には「スカラー倍」として `Potential` と推論される。
`ComplexQuantity` でも、`complex` 型の変数に別の複素物理量が入ると同じことが起きる。

### 原因

`__mul__` などのオーバーロードは「同じ型 → 自身の型」「別の物理量 → float」「float → 自身の型」の順に並んでいる。
「float だが物理量ではない」という型は Python の型システムでは書けないため、
`float` 型として渡された物理量は「float → 自身の型」のオーバーロードに当たってしまう。

これは「異なる物理量なら float に落とす」という規則と「Quantity は float のサブクラス」という設計の組み合わせから
生じる食い違いで、型注釈の書き方では解消できない。pyright はこの重なりを `reportOverlappingOverload` として
警告するため、`quantity.py` では意図的な重なりとして `# pyright: ignore[reportOverlappingOverload]` で抑制している。

### 当面の書き方

- 物理量を受け取る引数は `float` ではなく具体的な物理量型(`Potential` など)で注釈する。

---

## 3. QArray で、推論される型が実行時の型より粗くなる組み合わせ

QArray の演算子(`+ - * / abs`)と集約(`min / max / sum / mean`)には、推論が実行時の型と
一致するようにオーバーロードを定義している(`tests/test_quantity_array_types.py` で検証)。
ただし次の組み合わせは、推論が実行時の型を含む広い型(`NDArray[Any]` など)になる。
推論が誤っているわけではないが、QArray のメソッドを使うには型の絞り込みが要る。

| 式 | Pylance の推論 | 実行時の型 |
|---|---|---|
| `potential_array * raw_array`(素の ndarray との積・商) | `NDArray[Any]` | 同じ形状なら `QArray[Potential]`、ブロードキャストで次元が増えれば `ndarray` |
| `matrix + potential`(2 次元配列と葉の物理量の加減算) | `NDArray[Any]` | `QArray[QArray[Potential]]` |
| `abs(matrix)`(2 次元配列の絶対値) | `NDArray[Any]` | `QArray[QArray[Potential]]` |
| `potential_array.max(keepdims=True)`(追加の引数つきの集約) | `QuantityBase \| NDArray[Any]` | `QArray[Potential]` |

### 原因

- numpy の型注釈は配列の次元数・形状を静的に追えない。素の ndarray との演算では、結果が QArray を保つか
  (形状と dtype が元の配列と同じか)を静的に判定できない。
- QArray の型引数は「1 つ下の次元の要素型」だけで、2 次元配列の葉の物理量を型引数として持たない。
  そのため 2 次元配列と葉の物理量の演算を型付けできない。

---

## 4. QArray で、推論と実行時の型が食い違う組み合わせ

| 式 | Pylance の推論 | 実行時の型 |
|---|---|---|
| `array: QArray[Quantity] = potential_array` のあと `array + current` | `QArray[Quantity]` | `ndarray` |
| `abs(current_c_array)`、`current_c_array.real`(`_real_type` を指定していない複素物理量の配列) | `QArray[Unknown]` | `ndarray` |

### 原因

- 1 行目: QArray の型引数(要素型)は共変にしている(`QArray[Impedance]` を `QArray[ComplexQuantity[Resistance]]`
  として扱い、`real` / `abs` の型を付けるため)。一方、加減算では「要素型と同じ物理量なら型を保つ」ために
  要素型を引数にも使っている。共変の型変数を引数に使うのは本来の規則違反で、pyright の警告を抑制している。
  その結果、上位の型(`QArray[Quantity]`)として扱った配列では、別の物理量も「要素型」として受け付けてしまう。
  2. と同じく、具体的な物理量型で注釈していれば起きない。
- 2 行目: `ComplexQuantity` を型引数なしで継承し `_real_type` も指定していない複素物理量(`electrochemistry.CurrentC`)では、
  対になる実数型が決まらない。実行時は素の ndarray を返すが、静的には表現できない。
  `class CurrentC(ComplexQuantity[Current])` と `_real_type = Current` を指定すれば解消する
  (ただし `real` / `imag` / `abs` の戻り値が `float` から `Current` に変わる)。
