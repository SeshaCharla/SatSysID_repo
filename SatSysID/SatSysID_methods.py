import numpy as np
import SatSysID_funcs as sf
import matplotlib.pyplot as plt

class SatSys_ssd:
        """ The class that holds the data and methods for ssd SatSysID """

        def __init__(self, ssd_data, name):
                """ Initiates the class with ssd data """
                self.ssd = ssd_data
                self.name = name
                if 'rmc' in name.lower():
                        self.T0 = 10
                        self.Tr = 6
                        self.eta_min = 1
                        self.eps_max = 2.5
                elif 'hftp' in name.lower():
                        self.T0 = 5
                        self.Tr = 5
                        self.eta_min = 1
                        self.eps_max = 2.5
                else:
                        self.T0 = 5
                        self.Tr = 5
                        self.eta_min = 5 # For Truck Data
                        self.eps_max = 2.5
                # Calculating theta
                self.theta_LP, self.eps_bimodal, self.idx, self.Phi = self.detect_sat()
                self.theta_stats = self.get_theta_stats()
                # self.min_max = self.min_max_data()

        #==============================================================================================

        def min_max_data(self):
                """ Returns the dictionary for the min_max data """
                min_max = dict()
                for key in ['u1', 'u2', 'eta', 'T', 'F']:
                        min_max[key] = ( np.min(self.ssd[key][self.idx]), np.max(self.ssd[key][self.idx]) )
                return min_max

        # ===========================================================================================================

        def get_theta_stats(self):
                """ Get the statistics of the paramter estimates """
                Phi = self.Phi[self.idx,:]
                hfn_fit = sf.fit_dist(self.eps_bimodal, eps_max=self.eps_max)
                I_theta = sf.Fisher_Information(hfn_fit, Phi)
                C_theta = np.linalg.inv(I_theta)

                # Putting the caclulations into dictionary
                theta_stats = dict()
                theta_stats["eps"] = self.eps_bimodal[self.idx]
                theta_stats["hfn_fit"] = hfn_fit
                theta_stats['I_theta'] = I_theta
                theta_stats['C_theta'] = C_theta
                theta_stats['Phi'] = Phi
                eta_out = self.ssd['eta'][1:]
                theta_stats['eta'] = eta_out[self.idx]
                # theta_stats['p(x;theta)'] = np.prod(hfn_fit.fit_result.pxf(theta_stats["eps"]))       # For GRLT
                # ====
                return theta_stats

        # ==========================================================================================

        def detect_sat(self):
                """ Detect the saturated segments and return the LP solution and """
                Phi = sf.PhiSat_mat(self.ssd['T'], self.ssd['F'], self.ssd['u1'], T0=self.T0, Tr=self.Tr)
                H = self.ssd['eta']
                LP_res = sf.solve_LP(Phi[0:-1,:], H[1:], eta_min=self.eta_min, verbose=False)
                theta_LP = np.matrix(LP_res.x).T
                # Calculate the error
                eta_hat = np.asarray(Phi[0:-1, :] @ theta_LP).flatten()
                eps_bimodal = (eta_hat - self.ssd['eta'][1:])
                idx = [i for i in range(len(eps_bimodal))
                       if (eps_bimodal[i] <= self.eps_max)
                                and (eps_bimodal[i] >= 0)
                                and (self.ssd['eta'][i+1] >= self.eta_min)]
                return theta_LP, eps_bimodal, np.array(idx), Phi

        # ===========================================================================================

        def predict_eta_sat(self, ssd_ref):
                """ Predicts the response of this particular system to reference inputs ssd_ref"""
                self.ssd_ref = ssd_ref
                Phi_ref = sf.PhiSat_mat(ssd_ref['T'], ssd_ref['F'], ssd_ref['u1'], self.T0, self.Tr)
                self.eta_pred = np.asarray(Phi_ref[0:-1, :] @ self.theta_LP).flatten()
                self.sigma_pred = np.sqrt( np.array( [ (Phi_ref[j,:] @ self.theta_stats['C_theta'] @ Phi_ref[j,:].T)
                                                        for j in range(np.shape(Phi_ref)[0]-1) ] ))

        # =================================================================================================

        def temp_var(self, plot=True):
                """ Get the temperature variation of the Max. sigma """
                N = 1000
                T_min = min(self.ssd['T'][self.idx])
                T_max = max(self.ssd['T'][self.idx])
                T_lin = np.linspace((T_min-self.T0)/self.Tr, (T_max-self.T0)/self.Tr, N)
                Phi = np.matrix([np.array([T_lin[i]**2, T_lin[i], 1]) for i in range(N)])
                gamma_max = (Phi @ self.theta_LP).A1
                sigma_gamma_max = np.sqrt( np.array( [ (Phi[j,:] @ self.theta_stats['C_theta'] @  Phi[j,:].T)[0,0]
                                                        for j in range(N) ] ))
                if plot:
                        Temp = 10*((T_lin*self.Tr)+self.T0)+200
                        plt.plot(Temp, gamma_max, label=self.name + r' $\hat \alpha_{sat} \pm \sigma_{\alpha_{sat}}$')
                        plt.fill_between(Temp, gamma_max-sigma_gamma_max, gamma_max+sigma_gamma_max,
                                         alpha=0.2)
                return T_lin, gamma_max, sigma_gamma_max

        # ===================================================================================================

        def calc_Tw(self, theta_ref):
                """ Calculates the wald test's test-statistic given theta_ref """
                theta_diff = (self.theta_LP - theta_ref)
                self.Tw = (theta_diff.T @ self.theta_stats['I_theta'] @ theta_diff)[0,0]
                return self.Tw
