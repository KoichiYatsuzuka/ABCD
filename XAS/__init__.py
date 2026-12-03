import pandas as pd
import numpy as np

from dataclasses import dataclass
from typing import Optional, Self

from .. import common as cmn
from .. import data_object as do


"""
To do: ChiR空間の変数の演算（実部^2 + 虚部^2 = 絶対値^2など）
"""
class PhotonEnergy(cmn.Quantity):
    """入射光子エネルギー [eV]。"""
    pass

PhotonEnergyArray = cmn.QArray[PhotonEnergy]

class ChiMu(cmn.Quantity):
    """規格化吸収 chi*mu。"""
    pass

ChiMuArray = cmn.QArray[ChiMu]

class Frequency(cmn.Quantity):
    """in angstrom-1"""
    pass

FrequencyArray = cmn.QArray[Frequency]

class Distance(cmn.Quantity):
    """動径距離 R [angstrom]。"""
    pass

DistanceArray = cmn.QArray[Distance]

class ChiR_Mag(cmn.Quantity):
    """フーリエ変換 chi(R) の絶対値。"""
    pass

ChiR_MagArray = cmn.QArray[ChiR_Mag]


class ChiR_Re(cmn.Quantity):
    """chi(R) の実部。"""
    pass

ChiR_ReArray = cmn.QArray[ChiR_Re]


class ChiR_Im(cmn.Quantity):
    """chi(R) の虚部。"""
    pass

ChiR_ImArray = cmn.QArray[ChiR_Im]


class ChiR_Phase(cmn.Quantity):
    """chi(R) の位相。"""
    pass

ChiR_PhaseArray = cmn.QArray[ChiR_Phase]



@dataclass(frozen=True, repr=False)
class XAS(do.DataSeriese[PhotonEnergy, ChiMu]):
    pass

@dataclass(frozen=True, repr=False)
class InversedEXAFS(do.DataSeriese[Distance, ChiR_Mag]):
    
    _distance: DistanceArray
    @property
    def distance(self):
        return self._distance
    
    _chir_magnitude: ChiR_MagArray
    @property
    def chir_magnitude(self):
        return self._chir_magnitude
    
    _chir_real: Optional[ChiR_ReArray]
    @property
    def chir_real(self):
        return self._chir_real
    
    _chir_imaginary: Optional[ChiR_ImArray]
    @property
    def chir_imaginary(self):
        return self._chir_imaginary
    
    _chir_phase: Optional[ChiR_PhaseArray]
    @property
    def chir_phase(self):
        return self._chir_phase

    @property
    def x(self)->DistanceArray:
        return self._distance
    
    @property
    def y(self)->ChiR_MagArray:
        return self._chir_magnitude
    
    def to_data_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            np.stack([
                self._distance.float_array(),
                self._chir_magnitude.float_array(),
                self._chir_real.float_array() if self._chir_real is not None else [],
                self._chir_imaginary.float_array() if self._chir_imaginary is not None else [],
                self._chir_phase.float_array() if self._chir_phase is not None else []
            ], 1),
            columns = [
                "distance",
                "ChiR magnituite",
                "ChiR real",
                "ChiR imaginary",
                "ChiR phase",
            ]
        )
    
    @classmethod
    def from_data_frame(
        cls, 
        df: pd.DataFrame, 
        comment: list[str] = "", 
        condition: list[str] = "", 
        original_file_path: str = ""
        ) -> Self:
        
        return InversedEXAFS(
            _data_name = f"Generated from dataframe({cmn.extract_filename(original_file_path)})",
            _distance = DistanceArray(df["distance"].to_numpy()),
            _chir_magnitude = ChiR_MagArray(df["ChiR magnituite"].to_numpy()),
            _chir_real = ChiR_ReArray(df["ChiR real"].to_numpy()),
            _chir_imaginary = ChiR_ImArray(df["ChiR imaginary"].to_numpy()),
            _chir_phase = ChiR_PhaseArray(df["ChiR phase"].to_numpy())
        )
