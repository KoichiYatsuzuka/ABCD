"""
## ABCD: Analytical Bench for Chemical Data

測定データを扱うクラス群のパッケージ。
基本となる物理量・配列・データオブジェクトのクラスをここから直接 import できる。

    from ABCD import Quantity, QArray, DataSeriese

公開クラス:
    quantity.py
        QuantityBase    : 物理量型の共通抽象基底
        Quantity        : 実数の物理量(float のブランド型)
        ComplexQuantity : 複素数の物理量(complex のブランド型)
    quantity_array.py
        QArray          : 物理量の配列(np.ndarray のサブクラス)
    data_object.py
        DataSeriese     : x/y 系列を持つデータの抽象基底
        DataArray       : DataSeriese を並べた配列
        DataFile        : DataArray を持つファイルの抽象基底

note: 測定装置ごとのサブパッケージ(electrochemistry, Raman など)はここで
      import しない。サブパッケージは `from .. import data_object` で親を参照する
      ため、ここで読み込むと循環 import の原因になる。
"""
# 依存の順(quantity → quantity_array → data_object)に読み込む
from .quantity import ComplexQuantity, Quantity, QuantityBase
from .quantity_array import QArray
from .data_object import DataArray, DataFile, DataSeriese

__all__ = [
    "QuantityBase",
    "Quantity",
    "ComplexQuantity",
    "QArray",
    "DataSeriese",
    "DataArray",
    "DataFile",
]
