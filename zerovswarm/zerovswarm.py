import numpy as np
from pyscf import gto, scf, mp
import pickle
import matplotlib.pyplot as plt
import os, sys
import math

sys.path.append(os.path.abspath('/home/kemi/emaro/adapt_VQE/rotoadapt_analysis/str_geom'))

# Slowquant efficient unitary circuit generator
from slowquant.qiskit_interface.operators_circuits import single_excitation, double_excitation

# Slowquant Hamiltonian + utilities
from slowquant.unitary_coupled_cluster.operators import hamiltonian_full_space, hamiltonian_0i_0a
from slowquant.molecularintegrals.integralfunctions import one_electron_integral_transform, two_electron_integral_transform

from slowquant.unitary_coupled_cluster.util import iterate_t1_generalized, iterate_t2_generalized

# Qiskit utilities
from qiskit import QuantumCircuit
from qiskit_nature.second_q.mappers import JordanWignerMapper
from qiskit.circuit import Parameter
from qiskit_nature.second_q.operators import FermionicOp
from qiskit_nature.second_q.circuit.library import HartreeFock
from qiskit import transpile

# Rotoadapt routines
import rotoadapt_utils as ru

## DEFINE MOLECULE + CALCULATION

## LiH equilibrium
# geometry = 'H 0.000000 0.000000 0.000000; Li 1.595000 0.00000 0.000000' #LiH equilibrium
# AS = (4,6)

## BeH2 equilibrium
# geometry = 'Be 0.000000 0.000000 0.000000; H 1.33376 0.000000 0.000000; H -1.33376 0.000000 0.000000' #BeH2 equilibrium
# AS = (6,7)

## LiH stretched
#geometry = 'H 0.000000 0.000000 0.000000; Li 3.0000 0.00000 0.000000' #LiH stretched
#AS = (4,6)

## BeH2 stretched
#geometry = 'Be 0.000000 0.000000 0.000000; H 2.6675 0.000000 0.000000; H -2.6675 0.000000 0.000000' #BeH2 linear stretch
#AS = (6,7) 

## H2O stretched
geometry = 'O 0.000000  0.000000  0.000000; H  1.068895  1.461020  0.000000; H 1.068895  -1.461020  0.000000' #H2O stretched (symmetric - 1.81 AA) 
AS = (10, 7)

mol_obj = gto.Mole()
mol_obj.build(atom = geometry, basis = 'sto-3g', symmetry='c2v')
hf_obj = scf.RHF(mol_obj)
hf_obj.kernel()

nEL = AS[0]
nMO = AS[1]

cas_obj = hf_obj.CASCI(nMO, nEL)
cas_obj.kernel()

cas_en = cas_obj.e_tot-mol_obj.enuc
cas_rdm1 = cas_obj.make_rdm1()

print(f'Energy HF: {hf_obj.energy_tot()-mol_obj.enuc}, Energy CAS: {cas_en}')

# Getting integrals in MO basis

h_ao = mol_obj.intor('int1e_kin')+mol_obj.intor('int1e_nuc')
g_ao = mol_obj.intor('int2e')
mo_coeff = hf_obj.mo_coeff

h_mo = one_electron_integral_transform(mo_coeff,h_ao)
g_mo = two_electron_integral_transform(mo_coeff,g_ao)

## Import data from RSe (with generalized SD pool)

#folder_eq = '/home/kemi/emaro/adapt_VQE/rotoadapt_analysis/eq_geom'
folder_eq = '/home/kemi/emaro/adapt_VQE/rotoadapt_analysis/str_geom'

# calc_data = 'H4-4_4-eq-RSe-gen.pkl'
# calc_data = 'LiH-4_6-eq-RSe-gen.pkl'
# calc_data = 'BeH2-6_7-eq-RSe-gen.pkl'
# calc_data = 'H2O-10_7-eq-RSe-gen.pkl'

calc_data = 'H2O-10_7-str-RSe-gen.pkl'

with open(f'{folder_eq}/{calc_data}', 'rb') as f:
    output_data = pickle.load(f)

mol = output_data['molecule']
entraj = output_data['en_traj']
ci_ref = output_data['ref_data']['elec_en_ref']
meas_data = output_data['num_en_evals']
ansatz_data = output_data['ansatz_data']
# pool_data = output_data['pool_data']

excitation_idx = ansatz_data['excitation_idx']
excitation_type = ansatz_data['excitation_op_type']
opt_parameter = ansatz_data['thetas']

## ADAPT WAVE FUNCTION OPTIMIZATION

def adapt_wf_opt(excitation_idx, excitation_type, initial_thetas, ws=False):  # adapt_threshold for chemical accuracy
    '''
    Optimizes ADAPT WF given generator sequence starting from different optimization points

    Arguments
        excitation_idx: list of indeces of orbitals involved in excitation
        excitation_type: 'single' or 'double' excitation
        initial_thetas: list of 'warmed up' thetas
        ws: warm start on (True) or off (False)

    Returns
        energy_traj: optimized energy vs iterations
    '''
    # Initilize bare adapt wave function
    from slowquant.unitary_coupled_cluster.ups_wavefunction import WaveFunctionUPS

    # Define WaveFunction via SlowQuant
    WF = WaveFunctionUPS(
            hf_obj.mol.nelectron,
            AS,  #(num_active_electrons, num_active_orbitals)
            hf_obj.mo_coeff,
            h_ao,
            g_ao,
            "adapt",
            include_active_kappa=True,
        )

    energy_traj = [entraj[0]]
    counts_traj = [0]

    for i, (idx, type) in enumerate(zip(excitation_idx, excitation_type)):

        ## Initialize next layer of wave function
        WF.ups_layout.n_params += 1
        WF.ups_layout.excitation_indices.append(idx)
        WF.ups_layout.excitation_operator_type.append(type)
        WF.ups_layout.grad_param_R[f"p{WF.ups_layout.n_params:09d}"] = 2
        WF.ups_layout.param_names.append(f"p{WF.ups_layout.n_params:09d}")
        WF._thetas.append(0.0)

        ## Warm start switch on
        if ws == True:

            thetas = WF.thetas
            thetas[-1] = initial_thetas[i]
            WF.thetas = thetas

        print('Thetas',WF.thetas)
        print(WF.num_energy_evals)

        ## Optimization
        WF.run_wf_optimization_1step("slsqp", orbital_optimization=False)

        energy_traj.append(WF.energy_elec)
        counts_traj.append(WF.num_energy_evals)

    return energy_traj, counts_traj

num_iter = len(excitation_idx)

energy_traj_zero, counts_traj_zero = adapt_wf_opt(excitation_idx[0:num_iter], excitation_type[0:num_iter], opt_parameter[0:num_iter])

energy_traj_ws, counts_traj_ws = adapt_wf_opt(excitation_idx[0:num_iter], excitation_type[0:num_iter], opt_parameter[0:num_iter], True)

## Saving data

with open('H2O_str_energy_traj_zero', 'wb') as fp:
    pickle.dump(energy_traj_zero, fp)

with open('H2O_str_energy_traj_ws', 'wb') as fp:
    pickle.dump(energy_traj_ws, fp)

with open('H2O_str_cost_traj_zero', 'wb') as fp:
    pickle.dump(counts_traj_zero, fp)

with open('H2O_str_cost_traj_ws', 'wb') as fp:
    pickle.dump(counts_traj_ws, fp)
