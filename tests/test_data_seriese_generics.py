"""
DataSeriese サブクラスの型引数(ジェネリクス)の回帰テスト。

DataSeriese[X, Y] の X, Y を QArray 系(配列型)から Quantity 系(スカラー型)へ
変更したことに伴い、以下を検証する。
    1. data_handlers 内の DataSeriese の全サブクラス(孫クラスを含む)が
       期待表 EXPECTED_TYPE_ARGUMENTS に登録されている
       (新しいサブクラスを足したら表にも足すこと)。
    2. 各サブクラスの型引数がスカラーの物理量型(Quantity のサブクラスで、
       QArray ではない)であり、期待表と一致する。
    3. x / y を実装しているサブクラスでは、x / y が QArray[X] / QArray[Y] の
       インスタンスを返し、その要素が X / Y である。
    4. 基底クラスの型引数経由で取り出した先頭点の型が X / Y になる
       (静的には assert_type で pyright が検証し、実行時は type で検証する)。

実行方法(リポジトリ直下 c:/Users/koich/repositories/CRN から):
    python -m modules.data_handlers.test_data_seriese_generics
"""
from __future__ import annotations

import dataclasses
import types
import typing
from collections.abc import Callable
from typing import Any, Final, TypeVar, assert_type, cast

import numpy as np
import pandas as pd

import modules.data_handlers.common as cmn
import modules.data_handlers.data_object as do
import modules.data_handlers.electrochemistry as ec
import modules.data_handlers.electrochemistry.biologic  # noqa: F401  サブクラス探索用
import modules.data_handlers.photoelectron as pes
import modules.data_handlers.photoelectron.JEOL  # noqa: F401  サブクラス探索用
import modules.data_handlers.photoelectron.VersaProbe  # noqa: F401  サブクラス探索用
import modules.data_handlers.Raman as rmn
import modules.data_handlers.Raman.jasco  # noqa: F401  サブクラス探索用
import modules.data_handlers.Raman.Nanophoton  # noqa: F401  サブクラス探索用
import modules.data_handlers.UV_vis as uv
import modules.data_handlers.UV_vis.Shimadzu as shimadzu
import modules.data_handlers.UV_vis.SIS_OWG  # noqa: F401  サブクラス探索用
import modules.data_handlers.XAS as xas
import modules.data_handlers.XAS.Athena  # noqa: F401  サブクラス探索用
import modules.data_handlers.XAS.BL14B2  # noqa: F401  サブクラス探索用
import modules.data_handlers.XRD as xrd
import modules.data_handlers.XRD.ICDD as icdd
import modules.data_handlers.XRD.SmartLab  # noqa: F401  サブクラス探索用
import modules.data_handlers.XRD.ultima  # noqa: F401  サブクラス探索用
from modules.data_handlers.quantity import Quantity
from modules.data_handlers.quantity_array import QArray

# ダミー系列の点数
DUMMY_SERIES_LENGTH: Final[int] = 5

# サブクラス -> (X の期待型, Y の期待型)。孫クラスは親の型引数を継承する。
EXPECTED_TYPE_ARGUMENTS: Final[
    dict[type[do.DataSeriese[Any, Any]], tuple[type[Quantity], type[Quantity]]]
] = {
    ec.Voltammogram: (ec.Potential, ec.Current),
    ec.EIS: (ec.Resistance, ec.Resistance),
    ec.ChronoAmperogram: (cmn.Time, ec.Current),
    ec.ChronoPotentiogram: (cmn.Time, ec.Potential),
    xrd.XRDPattern: (xrd.Theta, xrd.DiffractionIntensity),
    icdd.ICDD: (xrd.Theta, xrd.DiffractionIntensity),
    xas.XAS: (xas.PhotonEnergy, xas.ChiMu),
    xas.InversedEXAFS: (xas.Distance, xas.ChiR_Mag),
    rmn.RamanSpectrum: (rmn.Wavenumber, rmn.RammanIntensity),
    uv.UV_VisSpectrum: (uv.Wavelength, uv.Absorption),
    shimadzu.Kinetics: (cmn.Time, uv.Absorption),
    pes.PhotoelectronSpectrum: (
        pes.PhotoelectronEnergy,
        pes.PhotoelectronIntensity,
    ),
}

SeriesT = TypeVar("SeriesT", bound="do.DataSeriese[Any, Any]")
QuantityX = TypeVar("QuantityX", bound=Quantity)
QuantityY = TypeVar("QuantityY", bound=Quantity)


def discover_subclasses(
    root_class: type[do.DataSeriese[Any, Any]],
) -> set[type[do.DataSeriese[Any, Any]]]:
    """
    root_class の全サブクラス(孫以下を含む)を再帰的に集める。

    引数
        root_class: 探索の起点クラス(root_class 自身は含めない)。
    返り値
        import 済みモジュールで定義されたサブクラスの集合。
    例
        discover_subclasses(do.DataSeriese)  # -> {ec.Voltammogram, ...}
    """
    found_subclasses: set[type[do.DataSeriese[Any, Any]]] = set()
    for direct_subclass in root_class.__subclasses__():
        found_subclasses.add(direct_subclass)
        found_subclasses |= discover_subclasses(direct_subclass)
    return found_subclasses


def resolve_type_arguments(
    series_class: type[do.DataSeriese[Any, Any]],
) -> tuple[object, ...]:
    """
    series_class が DataSeriese に与えている型引数を MRO を辿って取り出す。

    引数
        series_class: DataSeriese のサブクラス(孫クラスでも良い)。
    返り値
        (X, Y) の型引数のタプル。
    エラー
        どの祖先も DataSeriese[X, Y] と型引数を指定していなければ TypeError。
    例
        resolve_type_arguments(icdd.ICDD)  # -> (xrd.Theta, xrd.DiffractionIntensity)
    """
    for ancestor_class in series_class.__mro__:
        original_bases: tuple[object, ...] = ancestor_class.__dict__.get(
            "__orig_bases__", ()
        )
        for original_base in original_bases:
            if typing.get_origin(original_base) is do.DataSeriese:
                return typing.get_args(original_base)
    raise TypeError(
        "{} は DataSeriese に型引数を指定していない".format(series_class.__name__)
    )


def make_dummy_value(type_hint: object) -> object:
    """
    dataclass フィールドの型注釈から、ダミーの値を作る。

    引数
        type_hint: typing.get_type_hints で評価済みの型注釈。
    返り値
        特殊化済み QArray なら長さ DUMMY_SERIES_LENGTH の配列、Quantity なら 0.0、
        str なら "dummy"、list なら空リスト、DataFrame なら空の表、
        それ以外(素の QArray やテストに無関係な型)は None。
        Optional[T] は T として扱う。
    例
        make_dummy_value(ec.PotentialArray)  # -> PotentialArray([1.0, ..., 2.0])
    """
    if typing.get_origin(type_hint) in (typing.Union, types.UnionType):
        non_none_arguments: list[object] = [
            argument
            for argument in typing.get_args(type_hint)
            if argument is not types.NoneType
        ]
        if len(non_none_arguments) == 1:
            return make_dummy_value(non_none_arguments[0])
        return None
    if typing.get_origin(type_hint) is list:
        return []
    if not isinstance(type_hint, type):
        return None
    if issubclass(type_hint, QArray) and hasattr(type_hint, "_element_type"):
        return type_hint(np.linspace(1.0, 2.0, DUMMY_SERIES_LENGTH))
    if issubclass(type_hint, Quantity):
        return type_hint(0.0)
    if issubclass(type_hint, str):
        return "dummy"
    if issubclass(type_hint, pd.DataFrame):
        return pd.DataFrame(index=range(DUMMY_SERIES_LENGTH))
    return None


def build_dummy_instance(series_class: type[SeriesT]) -> SeriesT:
    """
    series_class の全 dataclass フィールドをダミー値で埋めたインスタンスを作る。
    フィールド構成(基底クラスのフィールドの有無)に依存しないよう、
    フィールド一覧と型注釈から引数を組み立てる。

    引数
        series_class: dataclass である DataSeriese のサブクラス。
    返り値
        series_class のインスタンス。
    例
        voltammogram = build_dummy_instance(ec.Voltammogram)
    """
    field_type_hints: dict[str, object] = typing.get_type_hints(series_class)
    constructor_kwargs: dict[str, object] = {
        field.name: make_dummy_value(field_type_hints[field.name])
        for field in dataclasses.fields(series_class)
    }
    # ダミー値は型注釈から作るので、コンストラクタの引数型は満たしている
    series_constructor = cast(Callable[..., SeriesT], series_class)
    return series_constructor(**constructor_kwargs)


def is_qarray_of(values: object, element_type: type[Quantity]) -> bool:
    """
    values が QArray[element_type](またはそのサブクラス)のインスタンスなら True。
    QArray[X] は実行時には本物のクラスだが、pyright は isinstance の第 2 引数に
    型引数付きのジェネリックを許さないため、MRO に含まれるかで判定する。

    引数
        values: 検査する値。
        element_type: 期待する要素の物理量型。
    返り値
        type(values) の MRO に QArray[element_type] があれば True。
    例
        is_qarray_of(ec.CurrentArray([1.0]), ec.Current)  # -> True
    """
    return QArray[element_type] in type(values).__mro__


def first_point(
    series: do.DataSeriese[QuantityX, QuantityY],
) -> tuple[QuantityX, QuantityY]:
    """
    基底クラスの x / y(QArray[X] / QArray[Y])経由で先頭点を取り出す。
    型引数 X, Y が正しく伝播しているかを静的・実行時の両方で確かめるために使う。

    引数
        series: x / y を実装した DataSeriese のサブクラスのインスタンス。
    返り値
        (x[0], y[0])
    例
        first_point(voltammogram)  # -> (Potential(1.0), Current(1.0))
    """
    return (series.x[0], series.y[0])


def overrides_x_and_y(series_class: type[do.DataSeriese[Any, Any]]) -> bool:
    """series_class が x と y の両方を実装(オーバーライド)していれば True。"""
    return (
        series_class.x is not do.DataSeriese.x
        and series_class.y is not do.DataSeriese.y
    )


def test_all_subclasses_are_listed() -> None:
    discovered_classes = discover_subclasses(do.DataSeriese)
    unlisted_classes = discovered_classes - set(EXPECTED_TYPE_ARGUMENTS)
    missing_classes = set(EXPECTED_TYPE_ARGUMENTS) - discovered_classes
    assert not unlisted_classes, "期待表に無いサブクラス: {}".format(
        unlisted_classes
    )
    assert not missing_classes, "見つからないサブクラス: {}".format(missing_classes)


def test_type_arguments_are_quantities() -> None:
    for series_class, expected_arguments in EXPECTED_TYPE_ARGUMENTS.items():
        type_arguments = resolve_type_arguments(series_class)
        assert type_arguments == expected_arguments, "{}: {} != {}".format(
            series_class.__name__, type_arguments, expected_arguments
        )
        for type_argument in type_arguments:
            assert isinstance(type_argument, type)
            assert issubclass(type_argument, Quantity), type_argument
            assert not issubclass(type_argument, QArray), type_argument


def test_x_and_y_return_qarray_of_type_arguments() -> None:
    checked_class_names: list[str] = []
    for series_class, (x_type, y_type) in EXPECTED_TYPE_ARGUMENTS.items():
        if not overrides_x_and_y(series_class):
            continue
        series_instance = build_dummy_instance(series_class)
        assert is_qarray_of(series_instance.x, x_type), series_class
        assert is_qarray_of(series_instance.y, y_type), series_class
        x_first, y_first = first_point(series_instance)
        assert type(x_first) is x_type, (series_class, type(x_first))
        assert type(y_first) is y_type, (series_class, type(y_first))
        checked_class_names.append(series_class.__name__)
    # x / y を持たない XAS と Kinetics 以外の 10 クラスを検査したはず
    assert len(checked_class_names) == 10, checked_class_names


def test_static_types_of_first_point() -> None:
    # assert_type は実行時には何もしない。静的検査(pyright)で型引数の伝播を確かめる。
    voltammogram = build_dummy_instance(ec.Voltammogram)
    assert_type(first_point(voltammogram), tuple[ec.Potential, ec.Current])
    eis = build_dummy_instance(ec.EIS)
    assert_type(first_point(eis), tuple[ec.Resistance, ec.Resistance])
    amperogram = build_dummy_instance(ec.ChronoAmperogram)
    assert_type(first_point(amperogram), tuple[cmn.Time, ec.Current])
    potentiogram = build_dummy_instance(ec.ChronoPotentiogram)
    assert_type(first_point(potentiogram), tuple[cmn.Time, ec.Potential])
    xrd_pattern = build_dummy_instance(xrd.XRDPattern)
    assert_type(
        first_point(xrd_pattern), tuple[xrd.Theta, xrd.DiffractionIntensity]
    )
    icdd_pattern = build_dummy_instance(icdd.ICDD)
    assert_type(
        first_point(icdd_pattern), tuple[xrd.Theta, xrd.DiffractionIntensity]
    )
    exafs = build_dummy_instance(xas.InversedEXAFS)
    assert_type(first_point(exafs), tuple[xas.Distance, xas.ChiR_Mag])
    raman_spectrum = build_dummy_instance(rmn.RamanSpectrum)
    assert_type(
        first_point(raman_spectrum), tuple[rmn.Wavenumber, rmn.RammanIntensity]
    )
    uv_vis_spectrum = build_dummy_instance(uv.UV_VisSpectrum)
    assert_type(first_point(uv_vis_spectrum), tuple[uv.Wavelength, uv.Absorption])
    photoelectron_spectrum = build_dummy_instance(pes.PhotoelectronSpectrum)
    assert_type(
        first_point(photoelectron_spectrum),
        tuple[pes.PhotoelectronEnergy, pes.PhotoelectronIntensity],
    )


def run_all_tests() -> None:
    """このファイルの test_* を順に実行し、結果を表示する。"""
    test_functions = [
        test_all_subclasses_are_listed,
        test_type_arguments_are_quantities,
        test_x_and_y_return_qarray_of_type_arguments,
        test_static_types_of_first_point,
    ]
    for test_function in test_functions:
        test_function()
        print("PASS", test_function.__name__)
    print("全 {} 件のテストが通過".format(len(test_functions)))


if __name__ == "__main__":
    run_all_tests()
