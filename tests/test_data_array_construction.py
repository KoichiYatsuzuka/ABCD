"""
DataArray の生成方法の回帰テスト。

DataArray[T](obj) のように dtype を省略しても、従来の DataArray[T](obj, T) と
同じ配列ができること、および dtype を省略した読み込み関数(jasco / Nanophoton /
SIS_OWG)が従来どおり DataArray を作り、meta を引き継ぐことを検証する。
    1. dtype を省略しても、渡しても、dtype が object で形と要素が一致する。
    2. meta をキーワードで渡すと、その値が meta に入る。省略時は空文字列。
    3. 各読み込み関数が、ダミーの測定ファイルから期待どおりの DataArray を作る。

実行方法(リポジトリ直下 c:/Users/koich/repositories/CRN から):
    python -m modules.data_handlers.tests.test_data_array_construction
"""
from __future__ import annotations

import os
import tempfile
from typing import Any, Final, TypeVar

import numpy as np

import modules.data_handlers.data_object as do
import modules.data_handlers.Raman as rmn
import modules.data_handlers.Raman.jasco as jasco
import modules.data_handlers.Raman.Nanophoton as nanophoton
import modules.data_handlers.UV_vis as uv
import modules.data_handlers.UV_vis.SIS_OWG as sis_owg

# DataArray に詰めるダミー系列の個数
DUMMY_ARRAY_LENGTH: Final[int] = 3

# ダミー系列 1 本あたりの点数
DUMMY_SERIES_LENGTH: Final[int] = 5

# dtype の省略を検証する系列の型
SeriesT = TypeVar("SeriesT", bound=do.DataSeriese[Any, Any])

# SIS_OWG のファイル先頭で読み飛ばされるヘッダ行(SIS_OWG.SKIPPING_ROWS_NUM 行)
SIS_OWG_HEADER_LINES: Final[list[str]] = [
    "header line {}".format(i) for i in range(sis_owg.SKIPPING_ROWS_NUM)
]


def assert_object_data_array(
    data_array: object,
    expected_length: int,
    expected_element_type: type,
    expected_meta: str,
) -> None:
    """
    data_array が、要素型・長さ・meta が期待どおりの object 型 DataArray であることを検査する。

    引数
        data_array: 検査する値。
        expected_length: 期待する要素数。
        expected_element_type: 全要素が持つべき型。
        expected_meta: 期待する meta の値。
    返り値
        なし(不一致なら AssertionError)。
    例
        assert_object_data_array(file.data, 1, rmn.RamanSpectrum, file_path)
    """
    assert isinstance(data_array, do.DataArray), type(data_array)
    assert data_array.dtype == np.dtype(np.object_), data_array.dtype
    assert data_array.shape == (expected_length,), data_array.shape
    for element in data_array:
        assert isinstance(element, expected_element_type), type(element)
    assert data_array.meta == expected_meta, data_array.meta


def write_text_file(file_path: str, lines: list[str], encoding: str) -> None:
    """
    lines を改行で連結して file_path に書き出す(ダミーの測定ファイル作成用)。

    引数
        file_path: 書き出し先のパス。既存ファイルは上書きされる。
        lines: 各行の文字列(改行文字は含めない)。
        encoding: 書き出しの文字コード。
    返り値
        なし。
    例
        write_text_file("dummy.txt", ["a", "b"], "UTF-8")
    """
    with open(file_path, "w", encoding=encoding, newline="\n") as file:
        file.write("\n".join(lines) + "\n")


def write_dummy_jasco_file(file_path: str) -> None:
    """
    Jasco1DRamanDataFile.load_file が読める最小のダミーファイルを書き出す。
    "XYDATA" の次の行までがヘッダ、"##### Extended Information" の 2 行前までがデータ。

    引数
        file_path: 書き出し先のパス。
    返り値
        なし。
    例
        write_dummy_jasco_file(os.path.join(directory, "raman.txt"))
    """
    write_text_file(
        file_path,
        [
            "TITLE,dummy_raman",
            "DATA TYPE,RAMAN SPECTRUM",
            "XYDATA",
            "",
            "100,1.0",
            "200,2.0",
            "300,3.0",
            "",
            "##### Extended Information",
            "dummy,extended",
        ],
        "UTF-8",
    )


def write_dummy_nanophoton_file(file_path: str) -> None:
    """
    Nanophoton.read_1D_data が読める最小のダミーファイル(Shift-JIS、タブ区切り)を書き出す。
    "wn" と強度の列が 3 組あり、read_1D_data は最後の組を除く 2 本のスペクトルを読む。

    引数
        file_path: 書き出し先のパス。
    返り値
        なし。
    例
        write_dummy_nanophoton_file(os.path.join(directory, "nanophoton.txt"))
    """
    write_text_file(
        file_path,
        [
            "Sample: dummy",
            "wn\tspotA\twn\tspotB\twn\tspotC",
            "100\t1.0\t100\t4.0\t100\t7.0",
            "200\t2.0\t200\t5.0\t200\t8.0",
            "300\t3.0\t300\t6.0\t300\t9.0",
        ],
        "Shift-JIS",
    )


def write_dummy_sis_owg_file(file_path: str) -> None:
    """
    SIS_OWG_Spectra.load_data が読める最小のダミーファイル(Shift-JIS、タブ区切り)を書き出す。
    波長は既定の切り出し範囲 (350, 750) を含む 300-800 nm。

    引数
        file_path: 書き出し先のパス。
    返り値
        なし。
    例
        write_dummy_sis_owg_file(os.path.join(directory, "owg_0.txt"))
    """
    data_lines: list[str] = [
        "{}\t{}".format(wavelength, 0.001 * wavelength)
        for wavelength in range(300, 801, 50)
    ]
    write_text_file(file_path, SIS_OWG_HEADER_LINES + data_lines, "Shift-JIS")


def build_dummy_raman_spectrum() -> rmn.RamanSpectrum:
    """
    点数 DUMMY_SERIES_LENGTH のダミーのラマンスペクトルを作る。

    引数
        なし。
    返り値
        RamanSpectrum のインスタンス。
    例
        spectrum = build_dummy_raman_spectrum()
    """
    return rmn.RamanSpectrum(
        _data_name="dummy_raman",
        _wavenumber=rmn.WavenumberArray(np.linspace(100.0, 300.0, DUMMY_SERIES_LENGTH)),
        _intensity=rmn.RammanIntensityArray(np.linspace(1.0, 3.0, DUMMY_SERIES_LENGTH)),
    )


def build_dummy_uv_vis_spectrum() -> uv.UV_VisSpectrum:
    """
    点数 DUMMY_SERIES_LENGTH のダミーの UV-vis スペクトルを作る。

    引数
        なし。
    返り値
        UV_VisSpectrum のインスタンス。
    例
        spectrum = build_dummy_uv_vis_spectrum()
    """
    return uv.UV_VisSpectrum(
        _data_name="dummy_uv_vis",
        _wavelength=uv.WavelengthArray(np.linspace(350.0, 750.0, DUMMY_SERIES_LENGTH)),
        _absorption=uv.AbsorptionArray(np.linspace(0.1, 0.5, DUMMY_SERIES_LENGTH)),
    )


def check_dtype_can_be_omitted(series_class: type[SeriesT], series_list: list[SeriesT]) -> None:
    """
    series_list から dtype ありとなしの DataArray を作り、両者が同じ配列になることを検査する。

    引数
        series_class: 要素の型(DataArray の型引数、および従来の dtype 引数に渡す型)。
        series_list: DataArray に詰める系列。書き換えない。
    返り値
        なし(不一致なら AssertionError)。
    例
        check_dtype_can_be_omitted(rmn.RamanSpectrum, [build_dummy_raman_spectrum()])
    """
    array_without_dtype = do.DataArray[series_class](series_list)
    # 従来の書き方との互換性を確かめるため、あえて dtype にクラスを渡す。
    # dtype の型は既定値から type[np.object_] と推論されるので、pyright はこの呼び出しを誤りとする。
    array_with_dtype = do.DataArray[series_class](series_list, series_class)  # pyright: ignore[reportArgumentType]

    assert_object_data_array(array_without_dtype, len(series_list), series_class, "")
    assert_object_data_array(array_with_dtype, len(series_list), series_class, "")
    for element_without_dtype, element_with_dtype, original in zip(
        array_without_dtype, array_with_dtype, series_list
    ):
        assert element_without_dtype is original
        assert element_with_dtype is original


def test_dtype_can_be_omitted() -> None:
    """dtype を省略した DataArray が、dtype に T を渡した従来の書き方と同じになる。"""
    check_dtype_can_be_omitted(
        rmn.RamanSpectrum,
        [build_dummy_raman_spectrum() for _ in range(DUMMY_ARRAY_LENGTH)],
    )
    check_dtype_can_be_omitted(
        uv.UV_VisSpectrum,
        [build_dummy_uv_vis_spectrum() for _ in range(DUMMY_ARRAY_LENGTH)],
    )


def test_meta_keyword() -> None:
    """meta をキーワードで渡すと、dtype を省略したまま meta が設定される。"""
    series_list = [build_dummy_raman_spectrum() for _ in range(DUMMY_ARRAY_LENGTH)]
    data_array = do.DataArray[rmn.RamanSpectrum](series_list, meta="dummy/path.txt")
    assert_object_data_array(data_array, DUMMY_ARRAY_LENGTH, rmn.RamanSpectrum, "dummy/path.txt")


def test_jasco_loader() -> None:
    """jasco の読み込み関数が、ファイルパスを meta に持つ DataArray を作る。"""
    with tempfile.TemporaryDirectory() as directory:
        file_path = os.path.join(directory, "raman.txt")
        write_dummy_jasco_file(file_path)
        data_file = jasco.Jasco1DRamanDataFile.load_file(file_path)
        assert_object_data_array(data_file.data, 1, rmn.RamanSpectrum, file_path)


def test_nanophoton_loader() -> None:
    """Nanophoton の読み込み関数が、ファイルパスを meta に持つ DataArray を作る。"""
    with tempfile.TemporaryDirectory() as directory:
        file_path = os.path.join(directory, "nanophoton.txt")
        write_dummy_nanophoton_file(file_path)
        data_file = nanophoton.read_1D_data(file_path)
        assert_object_data_array(data_file.data, 2, rmn.RamanSpectrum, file_path)


def test_sis_owg_loaders() -> None:
    """SIS_OWG の 1 ファイル読み込みと連番ファイル読み込みが DataArray を作る。"""
    with tempfile.TemporaryDirectory() as directory:
        path_with_format = os.path.join(directory, "owg_{}.txt")
        for file_number in range(2):
            write_dummy_sis_owg_file(path_with_format.format(file_number))

        single_file = sis_owg.SIS_OWG_Spectra.load_data(path_with_format.format(0))
        assert_object_data_array(single_file.data, 1, uv.UV_VisSpectrum, "")

        series_file = sis_owg.SIS_OWG_Spectra.load_data_series(path_with_format, (0, 1, 1))
        assert_object_data_array(series_file.data, 2, uv.UV_VisSpectrum, "")


def run_all_tests() -> None:
    """このファイルの test_* を順に実行し、結果を表示する。"""
    test_functions = [
        test_dtype_can_be_omitted,
        test_meta_keyword,
        test_jasco_loader,
        test_nanophoton_loader,
        test_sis_owg_loaders,
    ]
    for test_function in test_functions:
        test_function()
        print("PASS", test_function.__name__)
    print("全 {} 件のテストが通過".format(len(test_functions)))


if __name__ == "__main__":
    run_all_tests()
