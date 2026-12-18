import numpy as np

from pyscf import lib
from pyscf.lib import logger, module_method
from pyscf.cc import ccsd
from pyscf.cc import eom_rccsd
from pyscf.cc import gccsd
from pyscf import ucc
from pyscf.ucc import gintermediates as imds
from pyscf.ucc import ucc_ppt

einsum = lib.einsum

def vector_to_amplitudes_ip_cvs(vector, nmo, nocc, ncore):#r1.shape=ncore , r2_CC.shape=ncore*ncore*nvir, r2_CV.shape=ncore*nval*nvir
    nval = nocc - ncore
    nvir = nmo - nocc
    s1 = 0
    f1 = ncore
    s2 = f1
    f2 = f1 + ncore * (ncore-1)//2 * nvir
    s3 = f2
    f3 = s3 + ncore*nval*nvir

    r1 = vector[s1:f1]
    idx, idy = np.tril_indices(ncore, -1)
    r2_CC = np.zeros((ncore,ncore,nvir), dtype=vector.dtype)
    r2_CC[idx,idy] = vector[s2:f2].reshape(ncore*(ncore-1)//2,nvir)
    r2_CC[idy,idx] =-vector[s2:f2].reshape(ncore*(ncore-1)//2,nvir)
    r2_CV = vector[s3:f3].reshape(ncore,nval,nvir)

    r2 = np.zeros((ncore,nocc,nvir), dtype=vector.dtype)
    r2[:ncore,:ncore,:] = r2_CC
    r2[:ncore,ncore:,:] = r2_CV

    return r1, r2

def amplitudes_to_vector_ip_cvs(Hr1, Hr2_CC, Hr2_CV):
    ncore = Hr2_CV.shape[0]
    nval = Hr2_CV.shape[1]
    nvir = Hr2_CV.shape[2]

    s1 = 0
    f1 = ncore
    s2 = f1
    f2 = f1 + ncore*(ncore-1)//2 * nvir
    s3 = f2
    f3 = s3 + ncore*nval*nvir

    size = ncore + ncore*(ncore-1)*nvir//2 + ncore*nval*nvir 
    vector = np.zeros(size, dtype=Hr1.dtype)
    vector[s1:f1] = Hr1
    vector[s2:f2] = Hr2_CC[np.tril_indices(ncore, -1)].ravel()
    vector[s3:f3] = Hr2_CV.ravel()
    
    return vector


def ipccsd_matvec_cvs(eom, vector, imds=None, diag=None):
    if imds is None: imds = eom.make_imds()
    nocc = eom.nocc
    nmo = eom.nmo
    ncore = eom.ncore

    r1, r2 = eom.vector_to_amplitudes(vector, nmo, nocc, ncore)#r1.shape=ncore , r2_CC.shape=ncore*ncore*nvir, r2_CV.shape=ncore*nval*nvir
    r2_CC = r2[:ncore,:ncore,:]
    r2_CV = r2[:ncore,ncore:,:]
    r2_VC = -r2_CV.transpose(1,0,2).copy()

    # 1h-1h block
    Hr1 = -einsum('mi,m->i', imds.Hoo[:ncore,:ncore], r1)
    # 1h-2h1p block
    Hooov = np.asarray(imds.Hovoo).transpose(2,3,0,1)
    Hr1 += -einsum('nmie,mne->i', Hooov.conj()[ncore:,:ncore,:ncore,:], r2_CV)
    Hr1 += -0.5*einsum('nmie,mne->i', Hooov.conj()[:ncore,:ncore,:ncore,:], r2_CC)
    # 2h1p-1h block
    Hr2_CC =  -einsum('kbij,k->jib', imds.Hovoo[:ncore,:,:ncore,:ncore], r1)
    Hr2_CV =  -einsum('kbij,k->jib', imds.Hovoo[:ncore,:,ncore:,:ncore], r1) 
    # 2h1p-2h1p block
    foo = imds.eris.fock[:nocc,:nocc]
    fvv = imds.eris.fock[nocc:,nocc:]
    Hr2_CC +=  einsum('ae,ije->ija', fvv, r2_CC)
    Hr2_CV +=  einsum('ae,ije->ija', fvv, r2_CV)
    tmp1 = -einsum('mi,mja->ija', foo[:ncore,:ncore], r2_CC)
    Hr2_CC += tmp1 - tmp1.transpose(1,0,2)
    Hr2_CV += -einsum('mi,mja->ija', foo[:ncore,:ncore], r2_CV)

    Hr2_CV += -einsum('mi,jma->jia', foo[ncore:,ncore:], r2_CV)

    Hr2_CV += einsum('mnij,mna->ija', imds.Hoooo[:ncore,ncore:,:ncore,ncore:], r2_CV)
    Hr2_CV += 0.5*einsum('mnij,mna->ija', imds.Hoooo[:ncore,:ncore,:ncore,ncore:], r2_CC)
    Hr2_CC += einsum('mnij,mna->ija', imds.Hoooo[:ncore,ncore:,:ncore,:ncore], r2_CV)
    Hr2_CC += 0.5*einsum('mnij,mna->ija', imds.Hoooo[:ncore,:ncore,:ncore,:ncore], r2_CC)
    

    tmp2 = einsum('maei,mje->ija', imds.Hovvo[:ncore,:,:,:ncore], r2_CC)
    tmp2 += einsum('maei,jme->jia', imds.Hovvo[ncore:,:,:,:ncore], r2_CV)
    Hr2_CC += tmp2 - tmp2.transpose(1,0,2)
    
    Hr2_CV += einsum('maei,mje->ija', imds.Hovvo[:ncore,:,:,:ncore], r2_CV) 
    Hr2_CV += einsum('maei,jme->jia', imds.Hovvo[ncore:,:,:,ncore:], r2_CV)
    Hr2_CV += einsum('maei,jme->jia', imds.Hovvo[:ncore,:,:,ncore:], r2_CC)

    vector = eom.amplitudes_to_vector(Hr1, Hr2_CC, Hr2_CV)

    return vector


def ipccsd_diag_cvs(eom, imds=None):
    if imds is None: imds = eom.make_imds()
    t1, t2 = imds.t1, imds.t2
    nocc, nvir = t1.shape
    ncore = eom.ncore
    nval = nocc - ncore

    if ncore >= nocc:
        raise ValueError("Error: ncore shoud not equal to or greater than nocc.")

    mo_energy = imds.mo_energy
    e_core = mo_energy[:ncore]
    e_val = mo_energy[ncore:nocc]
    e_vir = mo_energy[nocc:]
    r1 = -np.diag(imds.Hoo[:ncore,:ncore])
    r2_CC = np.zeros((ncore,ncore,nvir), dtype=t1.dtype)
    r2_CV = np.zeros((ncore,nval,nvir), dtype=t1.dtype)

    e_CC = e_core[:,None].copy() + e_core.copy()
    r2_CC += e_CC[:,:,None].copy() - e_vir[None,None,:].copy()
    r2_CC = -r2_CC

    e_CV = e_core[:,None].copy() + e_val.copy()
    r2_CV += e_CV[:,:,None].copy() - e_vir[None,None,:].copy()
    r2_CV = -r2_CV
    
    vector = eom.amplitudes_to_vector(r1, r2_CC, r2_CV)

    return vector


def ipccsd_cvs(eom, nroots=1, koopmans=False, guess=None, eris=None, imds=None):
    '''Calculate (N-1)-electron charged excitations via IP-EOM-CCSD.

    Kwargs:
        nroots : int
            Number of roots (eigenvalues) requested
        koopmans : bool
            Calculate Koopmans'-like (quasiparticle) excitations only, targeting via
            overlap.
        guess : list of ndarray
            List of guess vectors to use for targeting via overlap.
    '''
    eom.converged, eom.e, eom.v \
            = eom_rccsd.kernel(eom, nroots, koopmans, guess, eris=eris, imds=imds)
    EOMIP_CVS.analyze(eom)
    return eom.e, eom.v 


def analyze_eigenvector_ip_cvs(eom, nroots=1, koopmans=False, guess=None, eris=None, imds=None, evec_print_tol=0.1): 

    header = ("\n*************************************************************"
              "\n           Eigenvector analysis summary"
              "\n*************************************************************")
    logger.info(eom, header)

    nocc = int(eom.nocc )
    nvir = int((eom.nmo - nocc))
    ncore = int(eom.ncore)
    nval = nocc - ncore
    n_singles = int(ncore)
    n_doubles_cc = ncore + ncore * (ncore-1) * nvir //2


    V = eom.vec

    logger.info(eom, "Number of core orbitals = %d", ncore)
    logger.info(eom, "Number of occupied orbitals = %d", nocc)
    logger.info(eom, "Number of virtual orbitals = %d", nvir)
    logger.info(eom, "Eigenvetor print threshold = %f\n", evec_print_tol) 

    for i in range(V.shape[1]):
        V1 = V[:n_singles,i]
        V2 = V[n_singles:n_doubles_cc,i]   
        V3 = V[n_doubles_cc:,i]
        V1dotV1 = np.dot(V1, V1)
        V2dotV2 = np.dot(V2.ravel(), V2.ravel()) 
        V3dotV3 = np.dot(V3.ravel(), V3.ravel())

        V_sq = V[:,i].copy()**2
        ind_idx = np.argsort(-V_sq)
        V_sq = V_sq[ind_idx]
        V_sorted = V[ind_idx,i].copy()

        V_sorted = V_sorted[ V_sq > evec_print_tol**2]
        ind_idx = ind_idx[V_sq > evec_print_tol**2]

        singles_idx = []
        doubles_cv_idx = []
        doubles_cc_idx = []
        singles_val = []
        doubles_cv_val = []
        doubles_cc_val = []

        iter_num = 0

        for orb_idx in ind_idx:
            if orb_idx < n_singles:
                i_idx = orb_idx + 1
                singles_idx.append(i_idx)
                singles_val.append(V_sorted[iter_num])

            if orb_idx >= n_singles and orb_idx < n_doubles_cc:
                orb_idx += 1
                p = orb_idx - n_singles 
                def subtract (w):
                    while w > nvir:
                        w -= nvir
                    return w
                a = subtract(p)
                def find_j(n):
                    sequence = [0]
                    current_max = 0 # 当前的最大值
                    while len(sequence) <= n: # 当生成的序列长度小于n时继续
                        sequence.append(0) # 添加0
                        for i in range(1,current_max + 2): # 从1到current_max + 1（包括current_max + 1）
                            sequence.append(i) # 添加递增的数字
                        current_max += 1 # 增加最大值，以便下一次循环时生成更大的序列
                    return sequence[n] # 返回第n个元素

                def find_i(a):
                    i = 1
                    while True :
                        if a >= (i - 1) * i // 2 + 1 and a <= i * (i + 1) // 2:
                            return i
                        i += 1
                J = find_j((p-1)//nvir) 
                I = find_i((p-1)//nvir + 1) 
                doubles_cc_idx.append((I + 1 , J + 1 , a  + nocc ))
                doubles_cc_val.append(V_sorted[iter_num])

            if orb_idx >= n_doubles_cc: 
                orb_idx = orb_idx - n_doubles_cc
                a = orb_idx % nvir
                j = (orb_idx // nvir) % nval
                I = (orb_idx // (nvir * nval)) % ncore
                doubles_cv_idx.append((I + 1 , j + 1  , a + 1 + nocc ))
                doubles_cv_val.append(V_sorted[iter_num])

            iter_num += 1
        logger.info(eom, "%s | root %d | norm(1h)[1core] = %6.4f | norm(2h1p)[2core-0valence] = %6.4f  | norm(2h1p)[1core-1valence] = %6.4f", eom.method, i, V1dotV1, V2dotV2 , V3dotV3)

        if singles_val:
            logger.info(eom, "\n1h block: ")
            logger.info(eom, "     I     V(I)")
            logger.info(eom, "--------------------")
            for idx, print_singles in enumerate(singles_idx):
                logger.info(eom, '   %4d     %7.4f', print_singles,
                        singles_val[idx])


        if doubles_cv_val:
            logger.info(eom, "\n2h1p block: ")
            logger.info(eom, "     I     j     a     V(I,j,a)")
            logger.info(eom, "-------------------------------")
            for idx, print_doubles in enumerate(doubles_cv_idx):
                logger.info(eom, '   %4d  %4d  %4d     %7.4f',
                        print_doubles[0], print_doubles[1], print_doubles[2],
                        doubles_cv_val[idx])
        
        if doubles_cc_val:
            logger.info(eom, "\n2h1p block: ")
            logger.info(eom, "     I     J     a     V(I,J,a)") 
            logger.info(eom, "-------------------------------")
            for idx, print_doubles in enumerate(doubles_cc_idx):
                logger.info(eom, '   %4d  %4d  %4d     %7.4f',
                        print_doubles[0], print_doubles[1], print_doubles[2],
                        doubles_cc_val[idx])

        logger.info(eom,
        "\n******************************************************\n")

def analyze(eom):
    eom.vec = np.array(eom.v).T.copy()
    eom.analyze_eigenvector()

class EOMIP_CVS(eom_rccsd.EOMIP):
    kernel = ipccsd_cvs
    ipccsd_cvs = ipccsd_cvs
    matvec = ipccsd_matvec_cvs
    get_diag = ipccsd_diag_cvs
    analyze = analyze
    analyze_eigenvector = analyze_eigenvector_ip_cvs

    amplitudes_to_vector = staticmethod(amplitudes_to_vector_ip_cvs)
    vector_to_amplitudes = module_method(vector_to_amplitudes_ip_cvs,
                                         absences=['nmo', 'nocc', 'ncore'])
    def __init__(self, mf):
        self._scf = mf
        self.method = mf.method
        self.ncore = mf.ncore
        super().__init__(mf)
        
    def vector_size(self):
        nocc = self.nocc
        nvir = self.nmo - nocc
        ncore = self.ncore
        nval = nocc - ncore
        return ncore + ncore * (ncore-1) * nvir //2 + ncore * nval * nvir   

    def make_imds(self, eris=None):
        imds = _IMDS(self._cc, eris)
        imds.make_cvs()
        return imds
    
    def gen_matvec(self, imds=None, **kwargs):
        if imds is None: imds = self.make_imds()
        diag = self.get_diag(imds)
        matvec = lambda xs: [self.matvec(x, imds) for x in xs]
        return matvec, diag


gccsd.GCCSD.EOMIP_CVS = lib.class_as_method(EOMIP_CVS)

class _IMDS:
    # Exactly the same as RCCSD IMDS except
    # -- rintermediates --> gintermediates
    # -- Loo, Lvv, cc_Fov --> Foo, Fvv, Fov
    # -- One less 2-virtual intermediate
    def __init__(self, cc, eris=None):
        self.verbose = cc.verbose
        self.stdout = cc.stdout
        self.t1 = cc.t1
        self.t2 = cc.t2
        self.t2_2 = cc.t2_2
        self.method = cc.method
        if eris is None:
            eris = cc.ao2mo()
        self.eris = eris
        self._made_shared = False
        self.made_ip_imds = False
        self.ncore = cc.ncore
        self.mo_energy = eris.mo_energy

    def make_cvs(self):
        cput0 = (logger.process_clock(), logger.perf_counter())

        if (self.method == "UCC3-s"):
            t1, t2_1, t2_2, eris = self.t1, self.t2, self.t2_2, self.eris
            self.Hoo = imds.Hoo_3s(self, t1, t2_1, t2_2, eris) 
            self.Hvv = imds.Hvv_3s(self, t1, t2_1, t2_2, eris) 
            self.Hovoo = imds.Hovoo_3s(self, t2_1, eris)
            self.Hoooo = np.asarray(eris.oooo)
        elif (self.method == "UCC3" or self.method == "qUCCSD"):
            t1, t2, eris = self.t1, self.t2, self.eris 
            self.Hoo = imds.Hoo(self, t1, t2, eris) 
            self.Hvv = imds.Hvv(self, t1, t2, eris)
            self.Hovoo = imds.Hovoo(self, t1, t2, eris)
            self.Hoooo = imds.Hoooo(self, t1, t2, eris)
        else :
            raise NotImplementedError(self.method)
        
        self.Hovvo = np.asarray(eris.ovvo)
        self.Hoovv = np.asarray(eris.oovv)
        self.made_ip_imds = True
        logger.timer_debug1(self, 'UCC-EPT IP intermediates', *cput0)
        return self
