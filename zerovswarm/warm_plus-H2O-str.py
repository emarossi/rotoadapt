import numpy as np
from pyscf import gto, scf, mp
import pickle
import os, sys
import math

sys.path.append(os.path.abspath('/home/kemi/emaro/adapt_VQE/rotoadapt'))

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

## DEFINE MOLECULE + CALCULATION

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

## Import data from RSe (with generalized SD pool)

folder_eq = '/home/kemi/emaro/adapt_VQE/rotoadapt_analysis/str_geom'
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

## HAMILTONIAN SPLITTING

mapper = JordanWignerMapper()

def H_fragments_to_qubit(H_frag, 
                         nMO, 
                         mapper = mapper):
    '''
    Maps H fragments from fermionic to qubit basis

    Arguments
        H_frag: tuple of fermionic H fragments (SQ objects)
        nMO: number of molecular orbitals
        mapper: fermions to qubits mapper
    
    Returns
        H1_qubit: H1 fragment in qubit basis
        H4_qubit: H4 fragment in qubit basis
        H0_qubit: H0 fragment in qubit basis
    '''
    # Convert Hamiltonian from SQ into Qiskit FermionicOp
    H1 = FermionicOp(
        H_frag[0].get_qiskit_form(nMO),
        num_spin_orbitals=nMO*2
    )

    H4 = FermionicOp(
        H_frag[1].get_qiskit_form(nMO),
        num_spin_orbitals=nMO*2
    )

    H0 = FermionicOp(
        H_frag[2].get_qiskit_form(nMO),
        num_spin_orbitals=nMO*2
    )

    # Convert to qubit basis
    H1_qubit = mapper.map(H1)
    H4_qubit = mapper.map(H4)
    H0_qubit = mapper.map(H0)

    return H1_qubit, H4_qubit, H0_qubit

def H_frag_dim(H_frag):
    '''
    Calculates dimension (in terms of number of commuting groups of the H fragments)
    
    Arguments
        H_frag: (H1_qubit, H4_qubit, H0_qubit) fragment tuple

    Returns
        H1_num_group, H4_num_group, H0_num_group: number of commuting group of Paulis in each fragment
    '''
    H1_qubit, H4_qubit, H0_qubit = H_fragments_to_qubit(H_frag, nMO=nMO, mapper=mapper)

    H1_num_group = len(H1_qubit.group_commuting(qubit_wise=True))
    H4_num_group = len(H4_qubit.group_commuting(qubit_wise=True))
    H0_num_group = len(H0_qubit.group_commuting(qubit_wise=True))

    return H1_num_group, H4_num_group, H0_num_group

H_pool_fragments = []

from rotoadapt_utils import H_split 
from slowquant.unitary_coupled_cluster.operators import G1, G2

# Determine H fragments for Efficient Rotoselect
for exc in excitation_idx:

    if len(exc) == 2:
        A = G1(*exc, True)
        H1, H4, H0 = H_split(WF.num_orbs, WF.h_mo, WF.g_mo, A)
        H_pool_fragments.append((H1, H4, H0))

    if len(exc) == 4:
        A = G2(*exc, True)
        H1, H4, H0 = H_split(WF.num_orbs, WF.h_mo, WF.g_mo, A)
        H_pool_fragments.append((H1, H4, H0))


## RUN WARM-START OPTIMIZATION
from slowquant.unitary_coupled_cluster.operator_state_algebra import expectation_value
from rotoadapt_utils import poly_min, landscape_tot

def adapt_warm_plut_opt(WF, excitation_idx, excitation_type, H_pool_fragments):  # adapt_threshold for chemical accuracy
    '''
    Builds ADAPT WF given generator sequence optimizing the appended operator (after full VQE of the other operators)
    '''
    energy_traj = [WF.energy_elec]
    counts_traj = [0]

    # Initialize previous energy and energy trajectory (here with HF energy)
    E_prev_adapt = energy_traj[0] # Starting from HF
    en_traj = [E_prev_adapt]

    # Initialize thetas sample
    thetas_samples = np.array([0, np.pi/3, 3*np.pi/2])

    for idx, type, H_frag in zip(excitation_idx, excitation_type, H_pool_fragments):

        print('OPERATOR->', idx)

        WF.ups_layout.n_params += 1
        WF.ups_layout.excitation_indices.append(idx)
        WF.ups_layout.excitation_operator_type.append(type)
        WF.ups_layout.grad_param_R[f"p{WF.ups_layout.n_params:09d}"] = 2
        WF.ups_layout.param_names.append(f"p{WF.ups_layout.n_params:09d}")
        WF._thetas.append(0.0)

        (H1, H4, H0) = H_frag

        # Determining dimension of the H fragments (in terms of number of commuting groups)
        H1_num_group, H4_num_group, H0_num_group = H_frag_dim(H_frag)
        frag_dim = {'H1': H1_num_group, 'H4': H4_num_group, 'H0': H0_num_group}
        frag_names = ['H1', 'H4', 'H0']

        # Sort the names using the dictionary values as the sorting key
        sorted_names = sorted(frag_names, key=lambda name: frag_dim[name])

        E1 = []
        E4 = []

        # MEASUREMENT - 2 SHOTS + Small part H (either H1 or H4) - 2 shots if either #Paulis_H1 or #Paulis_H4 = 0
        for theta in thetas_samples:

            thetas = WF.thetas
            thetas[-1] = theta
            WF.thetas = thetas

            # Recycling previous measurement for \theta = 0
            if theta == 0:

                if 'H1' in sorted_names[:2] and 'H0' in sorted_names[:2]:
                    print('theta = 0 - (H1, H0) < H4')
                    E0 = expectation_value(WF.ci_coeffs, [H0], WF.ci_coeffs, WF.ci_info)
                    E1.append(expectation_value(WF.ci_coeffs, [H1], WF.ci_coeffs, WF.ci_info))
                    E4.append(E_prev_adapt - E1[0] - E0)

                if 'H4' in sorted_names[:2] and 'H0' in sorted_names[:2]:
                    print('theta = 0 - (H4, H0) < H1')
                    E0 = expectation_value(WF.ci_coeffs, [H0], WF.ci_coeffs, WF.ci_info)
                    E4.append(expectation_value(WF.ci_coeffs, [H4], WF.ci_coeffs, WF.ci_info))
                    E1.append(E_prev_adapt - E4[0] - E0)

                if 'H1' in sorted_names[:2] and 'H4' in sorted_names[:2]:
                    print('theta = 0 - (H1, H4) < H0')
                    E1.append(expectation_value(WF.ci_coeffs, [H1], WF.ci_coeffs, WF.ci_info))
                    E4.append(expectation_value(WF.ci_coeffs, [H4], WF.ci_coeffs, WF.ci_info))
                    E0 = E_prev_adapt - E4[0] - E1[0]

            # Measure both H1 and H4 for next two \thetas
            else:
                print(f'MEASURING - {theta}')
                E1.append(expectation_value(WF.ci_coeffs, [H1], WF.ci_coeffs, WF.ci_info))
                E4.append(expectation_value(WF.ci_coeffs, [H4], WF.ci_coeffs, WF.ci_info))

        E1 = np.array(E1) + np.repeat([E0], 3)
        E4 = np.array(E4)

        ## FIND LANDSCAPE MINIMUM

        # Getting landscape coefficients by solving system of equations
        X1 = np.column_stack([np.ones_like(thetas_samples),
                            np.sin(thetas_samples), 
                            1-np.cos(thetas_samples),
                            ])
                
        A1, B1, C1 = np.linalg.solve(X1, E1)

        X4 = np.column_stack([np.ones_like(thetas_samples),
                            1/2*np.sin(2*thetas_samples),
                            1/2*np.sin(thetas_samples)**2,
                            ])
                
        A4, B4, C4 = np.linalg.solve(X4, E4)

        # Find thetas for min and max energy points by finding zeros of derivative polynomial
        pol_coeffs = np.array(poly_min(B1, C1, B4, C4))

        # Run np.roots only when pol_coeffs is not array of zeros (crashes otherwise)
        if pol_coeffs.all() == 0:
            theta_min_max = [0]

        else:
            # Removing complex roots
            roots = np.roots(pol_coeffs)                
            theta_min_max = 2*np.arctan(roots[np.isclose(roots.imag, 0)].real)

            if np.any(theta_min_max.imag > 1e-12):
                raise ValueError('Complex roots encountered')
        
        # Calculate min/max energy of total landscape
        E_min_max = landscape_tot(A1, B1, C1, A4, B4, C4, theta_min_max)      

        #Get energy minimum and corresponding theta
        E_min = np.min(E_min_max)
        theta_min = theta_min_max[np.argmin(E_min_max)]
        print('THETA MIN:', theta_min)

        thetas = WF.thetas
        thetas[-1] = theta_min
        WF.thetas = thetas

        WF.run_wf_optimization_1step("slsqp", orbital_optimization=False)
        en_traj.append(WF.energy_elec)
        counts_traj.append(WF.num_energy_evals)

        E_prev_adapt = float(WF.energy_elec)


    return en_traj, counts_traj

num_iter = len(excitation_idx)

energy_traj_ws, counts_traj_ws = adapt_warm_plut_opt(WF, excitation_idx, excitation_type, H_pool_fragments)

## Saving data

with open('H2O_str_energy_traj_warm_plus', 'wb') as fp:
    pickle.dump(energy_traj_ws, fp)

with open('H2O_str_cost_traj_warm_plus', 'wb') as fp:
    pickle.dump(counts_traj_ws, fp)
