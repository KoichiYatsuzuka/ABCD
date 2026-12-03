"""
Quantity / ComplexQuantity の乗除算の型伝播の回帰テスト。

同じ型同士の * / を「同じ型を保つ」規則へ変更したことに伴い、以下を検証する。
    1. 同じ型同士の * / は同じ型を保つ(ComplexQuantity の / だけは complex に落ちる)。
    2. 無次元スカラー(int / float / numpy スカラー、ComplexQuantity では complex も)との
       * / は同じ型を保つ。
    3. 異なる物理量や complex スカラーが絡む * / は素の float / complex に落ちる。
    4. ndarray との演算は配列側に委譲され、スカラーの物理量型にはならない。
静的な型は assert_type で pyright が検証し、実行時の型は type で検証する
(両方が一致することがこのテストの目的)。

実行方法(リポジトリ直下 c:/Users/koich/repositories/CRN から):
    python -m modules.data_handlers.tests.test_quantity_arithmetic
"""
from __future__ import annotations

import cmath
from typing import assert_type

import numpy as np

import modules.data_handlers.electrochemistry as ec
from modules.data_handlers.quantity import ComplexQuantity, Quantity


class Potential(Quantity):
    """テスト用の実数物理量 1。"""


class Current(Quantity):
    """テスト用の実数物理量 2(Potential とは別の物理量)。"""


class Resistance(Quantity):
    """Impedance の実部・虚部・絶対値の型。"""


class Conductance(Quantity):
    """Admittance の実部・虚部・絶対値の型。"""


class Impedance(ComplexQuantity[Resistance]):
    """テスト用の複素物理量 1。"""

    _real_type = Resistance


class Admittance(ComplexQuantity[Conductance]):
    """テスト用の複素物理量 2(Impedance とは別の物理量)。"""

    _real_type = Conductance


def assert_runtime_result(value: object, expected_type: type, expected_value: complex) -> None:
    """
    演算結果 value の実行時の型が expected_type と厳密に一致し、値が expected_value に
    十分近いことを検査する。

    引数
        value: 検査する演算結果。
        expected_type: 期待する型(サブクラスは不一致扱い)。
        expected_value: 期待する値。float でも complex でもよい。
    返り値
        なし(不一致なら AssertionError)。
    例
        assert_runtime_result(Potential(2.0) * 2.0, Potential, 4.0)
    """
    assert type(value) is expected_type, "型が違う: {} (期待: {})".format(
        type(value).__name__, expected_type.__name__
    )
    assert isinstance(value, (int, float, complex))
    assert cmath.isclose(complex(value), complex(expected_value), abs_tol=1e-12), (
        "値が違う: {} (期待: {})".format(value, expected_value)
    )


def test_same_type_keeps_type() -> None:
    """同じ型同士の * / は同じ型を保つ(ComplexQuantity の / のみ降格)。"""
    potential = Potential(2.0)
    impedance = Impedance(3 + 4j)

    product = potential * Potential(3.0)
    assert_type(product, Potential)
    assert_runtime_result(product, Potential, 6.0)

    quotient = potential / Potential(4.0)
    assert_type(quotient, Potential)
    assert_runtime_result(quotient, Potential, 0.5)

    complex_product = impedance * Impedance(1 - 2j)
    assert_type(complex_product, Impedance)
    assert_runtime_result(complex_product, Impedance, (3 + 4j) * (1 - 2j))

    complex_quotient = impedance / Impedance(1 - 2j)
    assert_type(complex_quotient, complex)
    assert_runtime_result(complex_quotient, complex, (3 + 4j) / (1 - 2j))


def test_plain_scalar_keeps_type() -> None:
    """無次元スカラーとの * / は同じ型を保つ。"""
    potential = Potential(2.0)
    impedance = Impedance(3 + 4j)

    assert_type(potential * 2.0, Potential)
    assert_runtime_result(potential * 2.0, Potential, 4.0)
    assert_type(potential * 2, Potential)
    assert_runtime_result(potential * 2, Potential, 4.0)
    assert_type(potential / 4.0, Potential)
    assert_runtime_result(potential / 4.0, Potential, 0.5)
    assert_type(potential * np.float64(2.0), Potential)
    assert_runtime_result(potential * np.float64(2.0), Potential, 4.0)
    # np.int64 は静的には float の一種ではないため、実行時の型だけを検証する
    assert_runtime_result(potential / np.int64(4), Potential, 0.5)
    # スカラーが左辺の場合、pyright は float.__mul__ を採用して float と推論する
    # (実行時は Potential.__rmul__ が優先されて Potential)。実行時の型だけを検証する。
    # 詳細は data_handlers/KNOWN_ISSUES.md の 1. を参照。
    assert_runtime_result(2.0 * potential, Potential, 4.0)

    assert_type(impedance * 2, Impedance)
    assert_runtime_result(impedance * 2, Impedance, 6 + 8j)
    assert_type(impedance * 1j, Impedance)
    assert_runtime_result(impedance * 1j, Impedance, (3 + 4j) * 1j)
    assert_type(impedance / 2.0, Impedance)
    assert_runtime_result(impedance / 2.0, Impedance, 1.5 + 2j)


def test_different_quantity_degrades() -> None:
    """異なる物理量が絡む * / は素の float / complex に落ちる。"""
    potential = Potential(2.0)
    current = Current(4.0)
    impedance = Impedance(3 + 4j)
    admittance = Admittance(1 - 1j)

    assert_type(potential * current, float)
    assert_runtime_result(potential * current, float, 8.0)
    assert_type(potential / current, float)
    assert_runtime_result(potential / current, float, 0.5)
    assert_type(current * potential, float)
    assert_runtime_result(current * potential, float, 8.0)

    assert_type(impedance * admittance, complex)
    assert_runtime_result(impedance * admittance, complex, (3 + 4j) * (1 - 1j))
    assert_type(impedance * potential, complex)
    assert_runtime_result(impedance * potential, complex, (3 + 4j) * 2.0)
    assert_type(potential * impedance, complex)
    assert_runtime_result(potential * impedance, complex, 2.0 * (3 + 4j))
    assert_type(potential / impedance, complex)
    assert_runtime_result(potential / impedance, complex, 2.0 / (3 + 4j))


def test_complex_scalar_degrades_real_quantity() -> None:
    """実数の物理量に complex スカラーが絡むと素の complex に落ちる。"""
    potential = Potential(2.0)

    assert_type(potential * 1j, complex)
    assert_runtime_result(potential * 1j, complex, 2j)
    assert_type(potential / 2j, complex)
    assert_runtime_result(potential / 2j, complex, -1j)


def test_ndarray_is_delegated() -> None:
    """ndarray との * / は配列側に委譲され、結果は素の ndarray になる。"""
    potential = Potential(2.0)
    array = np.array([1.0, 2.0])

    product = potential * array
    assert type(product) is np.ndarray
    assert np.allclose(product, [2.0, 4.0])
    quotient = potential / array
    assert type(quotient) is np.ndarray
    assert np.allclose(quotient, [2.0, 1.0])


def test_overridden_division_keeps_rules() -> None:
    """
    __truediv__ を独自に上書きしたサブクラス(electrochemistry.Potential のオーム則)でも、
    同じ型同士の除算は型を保ち、上書きした組み合わせはその型になる。
    """
    potential = ec.Potential(2.0)

    assert_type(potential / ec.Potential(4.0), ec.Potential)
    assert_runtime_result(potential / ec.Potential(4.0), ec.Potential, 0.5)
    assert_type(potential / ec.Current(4.0), ec.Resistance)
    assert_runtime_result(potential / ec.Current(4.0), ec.Resistance, 0.5)
    assert_type(potential / 4.0, ec.Potential)
    assert_runtime_result(potential / 4.0, ec.Potential, 0.5)
    assert_type(potential / ec.Resistance(4.0), float)
    assert_runtime_result(potential / ec.Resistance(4.0), float, 0.5)


def run_all_tests() -> None:
    """このファイルの test_* を順に実行し、結果を表示する。"""
    test_functions = [
        test_same_type_keeps_type,
        test_plain_scalar_keeps_type,
        test_different_quantity_degrades,
        test_complex_scalar_degrades_real_quantity,
        test_ndarray_is_delegated,
        test_overridden_division_keeps_rules,
    ]
    for test_function in test_functions:
        test_function()
        print("PASS", test_function.__name__)
    print("全 {} 件のテストが通過".format(len(test_functions)))


if __name__ == "__main__":
    run_all_tests()
