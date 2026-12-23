#%%
from __future__ import annotations
import numpy as np
import pandas as pd
from .. import electrochemistry as ec

from copy import deepcopy as copy
from dataclasses import dataclass
from typing import Optional, Final
from collections import namedtuple


from .. import common as cmn
from .. import data_object as do
from . import Voltammogram, EIS
from .. import electrochemistry as ec

BiologicFileInfo = namedtuple("BiologicFileInfo", ['skip_line_num', 'conditions'])

#------------------------------keys for DataFrame------------------------
#------------------------geneal------------------------------
KEY_POTENTIAL: Final[str] = "<Ewe>/V"
KEY_CURRENT: Final[str] = "<I>/mA"

#-----------------------EIS----------------------------------
KEY_FREQUENCY:Final[str] = "freq/Hz"
KEY_REAL_Z:Final[str] = "Re(Z)/Ohm"
KEY_NEG_IMAGINARY_Z: Final[str] = "-Im(Z)/Ohm"
KEY_ABS_Z: Final[str] = "|Z|/Ohm"
KEY_R_PHASE_DEG: Final[str] = "Phase(Z)/deg" #degree


def biologic_file_info(file_path)->BiologicFileInfo:
	with open(file_path, 'r', encoding='UTF-8') as file:
		raw_txt_lines = file.readlines()
		num_skip_lines = int(raw_txt_lines[1][18:])-1
	
	return BiologicFileInfo(num_skip_lines, num_skip_lines)

@dataclass(frozen=True)
class BioLogicVoltammogramData(do.DataFile[Voltammogram]):

	_data: do.DataArray[Voltammogram]

	@property
	def data(self):
		return self._data
	
	@cmn.immutator
	def update(self, data: list[Voltammogram]):
		"""
		### This method does not modify the instance itself.
		Use the returned instance.
		"""
		return BioLogicVoltammogramData(
			_data= data,
			_file_path = self._file_path,
			)
	
	@cmn.immutator
	def iR_correction(self, registance: ec.Resistance)->BioLogicVoltammogramData:
		tmp_voltammograms = []
		for voltammogram in self._data:
			tmp_voltammograms.append(voltammogram.IR_correction(registance))
		return self.update(
			do.DataArray[Voltammogram]((tmp_voltammograms)),
		)

	pass

@dataclass(frozen=True)
class BiologicEISData(do.DataFile[ec.EIS]):

	@classmethod
	def load_file(cls, file_path: str, encoding = "UTF-8"):
		with open(file_path, 'r', encoding=encoding) as file:
			raw_txt_lines = file.readlines()
			num_skip_lines = int(raw_txt_lines[1][18:])-1

		df = pd.read_csv(file_path, sep="\t", skiprows=num_skip_lines)


		# preparing to slice CVs
		cycle_border_list = [0]
		for i in range(0, df["cycle number"].size-1):
			if df["cycle number"][i] != df["cycle number"][i+1]:
				cycle_border_list.append(i+1)
		cycle_border_list.append(len(df["cycle number"]))

		# "end" is exclusive, as in python slices
		CycleRange = namedtuple("Cyclerange", ["begin", "end"])
		cycle_range_list: list[CycleRange] = []
		for i in range(len(cycle_border_list)-1):
			cycle_range_list.append(
				CycleRange(cycle_border_list[i], cycle_border_list[i+1])
				)

		eis_list = []

		for i, cycle_range in enumerate (cycle_range_list):
			tmp_eis = EIS(
				_real_Z = ec.ResistanceArray(np.array(df["Re(Z)/Ohm"][cycle_range.begin:cycle_range.end])),
				_imaginary_Z = ec.ResistanceArray(np.array(df["-Im(Z)/Ohm"][cycle_range.begin:cycle_range.end])),
				_frequency = ec.FrequencyArray(np.array(df["freq/Hz"][cycle_range.begin:cycle_range.end])),
				_data_name = "",
				_other_data = df.drop(columns=["Re(Z)/Ohm", "-Im(Z)/Ohm", "freq/Hz"])[cycle_range.begin:cycle_range.end].reset_index(),
			)
			eis_list.append(copy(tmp_eis))


		return BiologicEISData(
			_data = do.DataArray[EIS](eis_list),
			_file_path = file_path
		)

	"""_eis_ce_re: do.DataArray[ec.EIS]
	

	_eis_we_ce: do.DataArray[ec.EIS]"""


	""""""
	"""_eis: EIS

	@property
	def eis(self):
		return self._eis"""
	pass

@dataclass(frozen=True)
class BiologicCAData(do.DataFile[ec.ChronoAmperogram]):
	
	@classmethod
	def load_file(cls, file_path: str):
		skipped_line_num = biologic_file_info(file_path).skip_line_num
		df = pd.read_csv(file_path, sep="\t", skiprows=skipped_line_num)

		# preparing to slice CVs
		#cycle_border_list = [0]
		"""for i in range(0, df["Ns"].size-2):
			if df["Ns"][i] != df["Ns"][i+1]:
				cycle_border_list.append(i+1)
		cycle_border_list.append(len(df["Ns"])-1)
		"""
		
		"""	delta_Ns = df["Ns"].values[:-1] - df["Ns"].values[1:] #変わり目だけ
		#print(delta_Ns)
		ends_indexes = np.append(np.where(delta_Ns == -1), [len(df["Ns"].values)]) #-1が入っているところはそのcycleが終わるところ + データの一番最後
		"""
		"""delta_Ns = df["cycle number"].values[:-1] - df["cycle number"].values[1:] #変わり目だけ
		#print(delta_Ns)
		ends_indexes = np.append(np.where(delta_Ns == -1), [len(df["cycle number"].values)]) #-1が入っているところはそのcycleが終わるところ + データの一番最後

		starts_indexes = np.append(0, ends_indexes+1)"""
		starts_indexes = np.append(0, np.where(df["Ns changes"].values == 1))
		#print(starts_indexes)
		# "end" is exclusive, as in python slices
		ends_indexes = np.append(starts_indexes[1:], len(df["Ns changes"].values))
		#print(ends_indexes)

		CycleRange = namedtuple("Cyclerange", ["begin", "end"])
		cycle_range_list: list[CycleRange] = []
		
		for i in range(len(starts_indexes)):
			cycle_range_list.append(
				CycleRange(starts_indexes[i], ends_indexes[i])
				)
		
		ca_list:list[ec.ChronoAmperogram] = []
		for i, cycle_range in enumerate (cycle_range_list):
			#print(cycle_range)
			ca_list.append(
				ec.ChronoAmperogram(
					_data_name = cmn.extract_filename(file_path),
					_time = cmn.TimeArray(np.array(df["time/s"][cycle_range.begin:cycle_range.end])),
					_potential = ec.PotentialArray(np.array(df["Ewe/V"][cycle_range.begin:cycle_range.end])),
					_current = ec.CurrentArray(np.array(df["<I>/mA"][cycle_range.begin:cycle_range.end]))/1000, # mA->A
					_other_data = df.drop(columns=['time/s', 'Ewe/V', '<I>/mA'])[cycle_range.begin:cycle_range.end].reset_index(drop=True)
				)
			)
		return BiologicCAData(
			
			do.DataArray[ec.ChronoAmperogram](ca_list),
			_file_path = file_path,
			)
	
	pass

@dataclass(frozen=True)
class BiologicCPData(do.DataFile[ec.ChronoPotentiogram]):
	
	@classmethod
	def load_file(cls, file_path: str):
		skipped_line_num = biologic_file_info(file_path).skip_line_num
		df = pd.read_csv(file_path, sep="\t", skiprows=skipped_line_num)

		# preparing to slice CVs
		#cycle_border_list = [0]
		"""for i in range(0, df["Ns"].size-2):
			if df["Ns"][i] != df["Ns"][i+1]:
				cycle_border_list.append(i+1)
		cycle_border_list.append(len(df["Ns"])-1)
		"""
		
		#delta_Ns = df["cycle number"].values[:-1] - df["cycle number"].values[1:] #変わり目だけ
		#print(delta_Ns)
		#ends_indexes = np.append(np.where(delta_Ns == -1), [len(df["cycle number"].values)]) #-1が入っているところはそのcycleが終わるところ + データの一番最後
		starts_indexes = np.append(0, np.where(df["Ns changes"].values == 1))
		#starts_indexes = np.append(0, ends_indexes+1)
		# "end" is exclusive, as in python slices
		ends_indexes = np.append(starts_indexes[1:], len(df["Ns changes"].values))

		CycleRange = namedtuple("Cyclerange", ["begin", "end"])
		cycle_range_list: list[CycleRange] = []
		
		for i in range(len(starts_indexes)):
			cycle_range_list.append(
				CycleRange(starts_indexes[i], ends_indexes[i])
				)
		
		ca_list:list[ec.ChronoPotentiogram] = []
		for i, cycle_range in enumerate (cycle_range_list):
			#print(cycle_range)
			ca_list.append(
				ec.ChronoPotentiogram(
					_data_name = cmn.extract_filename(file_path),
					_time = cmn.TimeArray(np.array(df["time/s"][cycle_range.begin:cycle_range.end])),
					_potential = ec.PotentialArray(np.array(df["<Ewe/V>"][cycle_range.begin:cycle_range.end])),
					#_potential_CE = ec.PotentialArray(np.array(df["<Ece>/V"][cycle_range.begin:cycle_range.end])),
					_current = ec.CurrentArray(np.array(df["I/mA"][cycle_range.begin:cycle_range.end]))/1000, # mA->A
					_other_data = df.drop(["time/s", "<Ewe/V>", "I/mA"], axis=1)[cycle_range.begin:cycle_range.end].reset_index(drop=True)
				)
			)
		return BiologicCPData(
			
			do.DataArray[ec.ChronoPotentiogram](ca_list),
			_file_path = file_path,
			)
	
	pass

def load_biologic_CV(
		file_path: str, 
		reference_electrode: Optional[ec.ReferenceElectrode] = None,
		data_name: str = "")->BioLogicVoltammogramData:
	
	"""with open(file_path, 'r', encoding='UTF-8') as file:
		raw_txt_lines = file.readlines()
		num_skip_lines = int(raw_txt_lines[1][18:])-1"""
	
	if data_name == "":
		data_name = cmn.extract_filename(file_path)
	
	num_skip_lines = biologic_file_info(file_path).skip_line_num
	
	df = pd.read_csv(file_path, sep="\t", skiprows=num_skip_lines)

	# preparing to slice CVs
	cycle_border_list = [0]
	for i in range(0, df["cycle number"].size-1):
		if df["cycle number"][i] != df["cycle number"][i+1]:
			cycle_border_list.append(i+1)
	cycle_border_list.append(len(df["cycle number"]))

	# "end" is exclusive, as in python slices
	CycleRange = namedtuple("Cyclerange", ["begin", "end"])
	cycle_range_list: list[CycleRange] = []
	for i in range(len(cycle_border_list)-1):
		cycle_range_list.append(
			CycleRange(cycle_border_list[i], cycle_border_list[i+1])
			)

	# slicing
	voltammograms_list = []
	for i, cycle_range in enumerate (cycle_range_list):
		tmp_voltammogram = Voltammogram(
			#_data_name = cmn.extract_filename(file_path) + " " + str(i+1) + "th cycle",
			_data_name = data_name,
			_potential = ec.PotentialArray(np.array(df["Ewe/V"][cycle_range.begin:cycle_range.end])),
			_current = ec.CurrentArray(np.array(df["<I>/mA"][cycle_range.begin:cycle_range.end]/1000)),
			_RE = reference_electrode,
			#_conditions = raw_txt_lines[:num_skip_lines-1],
			_time = cmn.TimeArray(np.array(df["time/s"][cycle_range.begin:cycle_range.end])),
			_others_data = df.drop(columns=["Ewe/V", "<I>/mA", "time/s"])[cycle_range.begin:cycle_range.end].reset_index(),
		)
		voltammograms_list.append(copy(tmp_voltammogram))
	


	bl_voltammogram_data = BioLogicVoltammogramData(
		_data = do.DataArray[Voltammogram](voltammograms_list),
		_file_path = file_path
	)
	
	return bl_voltammogram_data

"""def load_biologic_EIS(file_path: str)->Optional[BiologicEISData]:

	with open(file_path, 'r', encoding='UTF-8') as file:
		raw_txt_lines = file.readlines()
		num_skip_lines = int(raw_txt_lines[1][18:])-1

	condition = raw_txt_lines[:num_skip_lines-1]
	df = pd.read_csv(file_path, sep="\t", skiprows=num_skip_lines)


	# preparing to slice CVs
	cycle_border_list = [0]
	for i in range(0, df["cycle number"].size-2):
		if df["cycle number"][i] != df["cycle number"][i+1]:
			cycle_border_list.append(i+1)
	cycle_border_list.append(len(df["cycle number"])-1)

	CycleRange = namedtuple("Cyclerange", ["begin", "end"])
	cycle_range_list: list[CycleRange] = []
	for i in range(len(cycle_border_list)-1):
		cycle_range_list.append(
			CycleRange(cycle_border_list[i], cycle_border_list[i+1]-1)
			)
		
	eis_list = []

	for i, cycle_range in enumerate (cycle_range_list):
		tmp_eis = EIS(
			_real_Z = ec.ImpedanceArray(np.array(df["Re(Z)/Ohm"][cycle_range.begin:cycle_range.end]), meta=file_path),
			_imaginary_Z = ec.ImpedanceArray(np.array(df["-Im(Z)/Ohm"][cycle_range.begin:cycle_range.end]), meta=file_path),
			_frequency = ec.FrequencyArray(np.array(df["freq/Hz"][cycle_range.begin:cycle_range.end]), meta=file_path),
			_data_name = "",
			_others_data = df.drop(columns=["Re(Z)/Ohm", "-Im(Z)/Ohm", "freq/Hz"])[cycle_range.begin:cycle_range.end].reset_index(),
			_comment = ["file: "+cmn.extract_filename(file_path)],
			_condition = condition,
			_original_file_path = file_path
		)
		eis_list.append(copy(tmp_eis))


	return BiologicEISData(
		_data = do.DataArray[EIS](eis_list),
		_data_name = cmn.extractS_filename(file_path),
		_comment = ["file: "+cmn.extract_filename(file_path)],
		_condition = condition,
		_file_path = file_path
	)

	return BiologicEISData(
		_data = [EIS(
			_real_Z = ec.ImpedanceArray(np.array(df["Re(Z)/Ohm"]), meta=file_path),
			_imaginary_Z = ec.ImpedanceArray(np.array(df["-Im(Z)/Ohm"]), meta=file_path),
			_frequency = ec.FrequencyArray(np.array(df["freq/Hz"]), meta=file_path),
			_data_name = "",
			_others_data = df.drop(columns=["Re(Z)/Ohm", "-Im(Z)/Ohm", "freq/Hz"]),
			_comment = ["file: "+cmn.extract_filename(file_path)],
			_condition = condition,
			_original_file_path = file_path
		)],
		_data_name = cmn.extract_filename(file_path),
		_comment = ["file: "+cmn.extract_filename(file_path)],
		_condition = condition,
		_file_path = file_path
	)
	pass"""

"""def load_biologic_mpt(file_path: str)->Union[Voltammogram, BiologicEIS]:
	with open(file_path, 'r', encoding='UTF-8') as file:
		lines = file.readlines()
	
	determinator = lines[3]
	match determinator:
		case determinator if determinator == "Cyclic Voltammetry" or determinator == "Cyclic Voltammetry Advanced":
			load_biologic_CV(file_path)
		
		case _:
			print("Not made")


"""