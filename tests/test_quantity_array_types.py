"""
QArray の演算子・集約の、静的型と実行時の型の一致を検証する回帰テスト。

QArray の演算子(+ - * / abs)と集約(min / max / sum / mean)にオーバーロードを
定義し、静的型を __array_ufunc__ の型伝播規則に合わせたことに伴い、以下を検証する。
    1. 加減算: 同じ型の配列・葉の物理量が相手なら型を保ち、それ以外は素の ndarray。
    2. 乗除算: 無次元スカラーとの演算だけ型を保ち、物理量や配列同士では素の ndarray。
    3. 複素数の配列: 複素スカラー倍は型を保ち、abs / real / imag は対の実数型の配列。
    4. QArray を継承したクラス(CurrentArray など)は演算後もそのクラスを保つ。
    5. 集約: 1 次元配列は葉の物理量、2 次元配列は軸なしで葉・軸ありで 1 次元配列。
    6. 2 次元配列: 同じ型・行(要素型)との加減算とスカラー倍は型を保つ。
    7. 素の ndarray との積は、形状次第で QArray にも ndarray にもなるため、
       静的には NDArray[Any] になる(実行時の型はそれに含まれる)。
静的な型は assert_type で pyright が検証し、実行時の型は type で検証する。

実行方法(リポジトリ直下 c:/Users/koich/repositories/CRN から):
    python -m modules.data_handlers.tests.test_quantity_array_types
"""
from __future__ import annotations

from typing import Any, assert_type

import numpy as np
from numpy.typing import NDArray

from modules.data_handlers.quantity import ComplexQuantity, Quantity
from modules.data_handlers.quantity_array import QArray


class Potential(Quantity):
    """テスト用の実数物理量 1。"""


class Current(Quantity):
    """テスト用の実数物理量 2(Potential とは別の物理量)。"""


class Resistance(Quantity):
    """Impedance の実部・虚部・絶対値の型。"""


class Impedance(ComplexQuantity[Resistance]):
    """テスト用の複素物理量。"""

    _real_type = Resistance


class CurrentArray(QArray[Current]):
    """カスタムメソッドを持つ継承クラス(electrochemistry.CurrentArray と同じ形)。"""

    def doubled(self) -> CurrentArray:
        """2 倍した配列を返す(継承クラスのメソッドが使えることの確認用)。"""
        return self * 2.0


PotentialArray = QArray[Potential]
ImpedanceArray = QArray[Impedance]
PotentialMatrix = QArray[QArray[Potential]]


def assert_runtime_type(value: object, expected_type: type) -> None:
    """
    value の実行時の型が expected_type と厳密に一致することを検査する。

    引数
        value: 検査する演算結果。
        expected_type: 期待する型(サブクラスは不一致扱い)。
    返り値
        なし(不一致なら AssertionError)。
    例
        assert_runtime_type(PotentialArray([1.0]) * 2.0, PotentialArray)
    """
    assert type(value) is expected_type, "型が違う: {} (期待: {})".format(
        type(value).__name__, expected_type.__name__
    )


def test_add_sub() -> None:
    """加減算は、同じ型の配列・葉の物理量が相手なら型を保つ。"""
    potential_array = PotentialArray([1.0, 2.0])
    potential = Potential(0.5)

    assert_type(potential_array + potential_array, QArray[Potential])
    assert_runtime_type(potential_array + potential_array, PotentialArray)
    assert_type(potential_array + potential, QArray[Potential])
    assert_runtime_type(potential_array + potential, PotentialArray)
    assert_type(potential + potential_array, QArray[Potential])
    assert_runtime_type(potential + potential_array, PotentialArray)
    assert_type(potential_array - potential, QArray[Potential])
    assert_runtime_type(potential_array - potential, PotentialArray)
    assert_type(potential - potential_array, QArray[Potential])
    assert_runtime_type(potential - potential_array, PotentialArray)
    assert np.allclose(potential - potential_array, [-0.5, -1.5])

    # 素の float や別の物理量の配列との加減算は素の ndarray
    assert_type(potential_array + 1.0, NDArray[Any])
    assert_runtime_type(potential_array + 1.0, np.ndarray)
    current_array = QArray[Current]([1.0, 2.0])
    assert_type(potential_array + current_array, NDArray[Any])
    assert_runtime_type(potential_array + current_array, np.ndarray)


def test_mul_div() -> None:
    """乗除算は、無次元スカラーとの演算だけ型を保つ。"""
    potential_array = PotentialArray([1.0, 2.0])
    potential = Potential(2.0)

    assert_type(potential_array * 2.0, QArray[Potential])
    assert_runtime_type(potential_array * 2.0, PotentialArray)
    assert_type(potential_array * 2, QArray[Potential])
    assert_runtime_type(potential_array * 2, PotentialArray)
    assert_type(2.0 * potential_array, QArray[Potential])
    assert_runtime_type(2.0 * potential_array, PotentialArray)
    assert_type(potential_array * np.float64(2.0), QArray[Potential])
    assert_runtime_type(potential_array * np.float64(2.0), PotentialArray)
    assert_type(potential_array / 2.0, QArray[Potential])
    assert_runtime_type(potential_array / 2.0, PotentialArray)
    assert np.allclose(potential_array / 2.0, [0.5, 1.0])

    # 物理量・配列同士、実数配列と複素スカラーの演算は素の ndarray
    assert_type(potential_array * potential_array, NDArray[Any])
    assert_runtime_type(potential_array * potential_array, np.ndarray)
    assert_type(potential_array * potential, NDArray[Any])
    assert_runtime_type(potential_array * potential, np.ndarray)
    assert_type(potential * potential_array, NDArray[Any])
    assert_runtime_type(potential * potential_array, np.ndarray)
    assert_type(potential_array / potential_array, NDArray[Any])
    assert_runtime_type(potential_array / potential_array, np.ndarray)
    assert_type(potential_array / potential, NDArray[Any])
    assert_runtime_type(potential_array / potential, np.ndarray)
    assert_type(potential_array * 1j, NDArray[Any])
    assert_runtime_type(potential_array * 1j, np.ndarray)
    # スカラー / 配列 は次元が反転するため素の ndarray(numpy の型注釈のまま)
    assert_runtime_type(2.0 / potential_array, np.ndarray)


def test_complex_array() -> None:
    """複素数の配列は複素スカラー倍で型を保ち、abs / real / imag は対の実数型の配列。"""
    impedance_array = ImpedanceArray([3 + 4j, 1 - 1j])

    assert_type(impedance_array * 1j, QArray[Impedance])
    assert_runtime_type(impedance_array * 1j, ImpedanceArray)
    assert_type(1j * impedance_array, QArray[Impedance])
    assert_runtime_type(1j * impedance_array, ImpedanceArray)
    assert_type(impedance_array * 2.0, QArray[Impedance])
    assert_runtime_type(impedance_array * 2.0, ImpedanceArray)
    assert_type(impedance_array + Impedance(1j), QArray[Impedance])
    assert_runtime_type(impedance_array + Impedance(1j), ImpedanceArray)

    assert_type(abs(impedance_array), QArray[Resistance])
    assert_runtime_type(abs(impedance_array), QArray[Resistance])
    assert np.allclose(abs(impedance_array), [5.0, np.sqrt(2.0)])
    assert_type(impedance_array.real, QArray[Resistance])
    assert_runtime_type(impedance_array.real, QArray[Resistance])
    assert_type(impedance_array.imag, QArray[Resistance])
    assert_runtime_type(impedance_array.imag, QArray[Resistance])


def test_subclass_is_preserved() -> None:
    """QArray を継承したクラスは、型を保つ演算の後もそのクラスのまま。"""
    current_array = CurrentArray([1.0, -2.0])

    assert_type(current_array * 2.0, CurrentArray)
    assert_runtime_type(current_array * 2.0, CurrentArray)
    assert_type(current_array + current_array, CurrentArray)
    assert_runtime_type(current_array + current_array, CurrentArray)
    assert_type(current_array - Current(1.0), CurrentArray)
    assert_runtime_type(current_array - Current(1.0), CurrentArray)
    assert_type(abs(current_array), CurrentArray)
    assert_runtime_type(abs(current_array), CurrentArray)
    assert_type((current_array * 2.0).doubled(), CurrentArray)
    assert np.allclose((current_array * 2.0).doubled(), [4.0, -8.0])


def test_reductions() -> None:
    """集約は 1 次元配列で葉の物理量、2 次元配列で軸なしなら葉・軸ありなら 1 次元配列。"""
    potential_array = PotentialArray([1.0, 3.0])
    matrix = PotentialMatrix([[1.0, 2.0], [3.0, 4.0]])

    assert_type(potential_array.min(), Potential)
    assert_runtime_type(potential_array.min(), Potential)
    assert_type(potential_array.max(), Potential)
    assert_runtime_type(potential_array.max(), Potential)
    assert_type(potential_array.sum(), Potential)
    assert_runtime_type(potential_array.sum(), Potential)
    assert_type(potential_array.mean(), Potential)
    assert_runtime_type(potential_array.mean(), Potential)
    assert potential_array.mean() == 2.0
    assert_type(potential_array.min(axis=0), Potential)
    assert_runtime_type(potential_array.min(axis=0), Potential)
    assert_type(CurrentArray([1.0, 2.0]).mean(), Current)
    assert_runtime_type(CurrentArray([1.0, 2.0]).mean(), Current)
    assert_type(ImpedanceArray([1j, 3j]).mean(), Impedance)
    assert_runtime_type(ImpedanceArray([1j, 3j]).mean(), Impedance)

    assert_type(matrix.min(), Potential)
    assert_runtime_type(matrix.min(), Potential)
    assert_type(matrix.mean(axis=0), QArray[Potential])
    assert_runtime_type(matrix.mean(axis=0), PotentialArray)
    assert np.allclose(matrix.mean(axis=0), [2.0, 3.0])
    assert_type(matrix.sum(axis=1), QArray[Potential])
    assert_runtime_type(matrix.sum(axis=1), PotentialArray)

    # keepdims などを渡すと、配列にも物理量にもなり得るため静的には両方の合併
    kept = potential_array.max(keepdims=True)
    assert_runtime_type(kept, PotentialArray)


def test_two_dimensional() -> None:
    """2 次元配列は、同じ型・行(要素型)との加減算とスカラー倍で型を保つ。"""
    matrix = PotentialMatrix([[1.0, 2.0], [3.0, 4.0]])

    assert_type(matrix + matrix, QArray[QArray[Potential]])
    assert_runtime_type(matrix + matrix, PotentialMatrix)
    assert_type(matrix * 2.0, QArray[QArray[Potential]])
    assert_runtime_type(matrix * 2.0, PotentialMatrix)
    assert_type(matrix + matrix[0], QArray[QArray[Potential]])
    assert_runtime_type(matrix + matrix[0], PotentialMatrix)
    assert np.allclose(matrix + matrix[0], [[2.0, 4.0], [4.0, 6.0]])
    assert_type(matrix + 1.0, NDArray[Any])
    assert_runtime_type(matrix + 1.0, np.ndarray)


def test_shape_dependent_results() -> None:
    """
    素の ndarray との乗除算は、形状・dtype 次第で QArray にも ndarray にもなるため、
    静的には両方を含む NDArray[Any] になる(実行時は同じ形状なら QArray)。
    """
    potential_array = PotentialArray([1.0, 2.0])
    raw_array = np.array([2.0, 4.0])

    product = potential_array * raw_array
    assert_type(product, NDArray[Any])
    assert_runtime_type(product, PotentialArray)
    broadcast = potential_array * np.ones((2, 2))
    assert_type(broadcast, NDArray[Any])
    assert_runtime_type(broadcast, np.ndarray)


def run_all_tests() -> None:
    """このファイルの test_* を順に実行し、結果を表示する。"""
    test_functions = [
        test_add_sub,
        test_mul_div,
        test_complex_array,
        test_subclass_is_preserved,
        test_reductions,
        test_two_dimensional,
        test_shape_dependent_results,
    ]
    for test_function in test_functions:
        test_function()
        print("PASS", test_function.__name__)
    print("全 {} 件のテストが通過".format(len(test_functions)))


if __name__ == "__main__":
    run_all_tests()
