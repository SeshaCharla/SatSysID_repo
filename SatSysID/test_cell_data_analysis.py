import numpy as np
from DataProcessing.TestCellData import decimate_data as dd
from DataProcessing.TestCellData import unit_convs as uc
import matplotlib.pyplot as plt
from SatSysID import SatSysID_funcs as sf
from SatSysID.SatSysID_methods import SatSys_ssd

# =====================================================
j = 1
set_names = ['cftp', 'hftp', 'rmc']
data_set = set_names[j]
dat = [dd.decimatedTestData(0, j+3*i) for i in range(1,4)] + [dd.decimatedTestData(1, j+3*i) for i in range(1)]

N = len(dat)
# tst_data = decimate_data.load_decimated_test_data_set()

ssd_sat_sys = [SatSys_ssd(dat[i].ssd, dat[i].name + "_FTIR") for i in range(N)]
iod_sat_sys = [SatSys_ssd(dat[i].iod, dat[i].name + "_NOx") for i in range(N)]
for i in range(N):
        ssd_sat_sys[i].predict_eta_sat(dat[-1].ssd)
        iod_sat_sys[i].predict_eta_sat(dat[-1].iod)



# Printing the Estimation Results table
print("\nFTIR Measurement Results:")
print(r'$\theta_1$ & $\theta_2$ & $\theta_3$ & $\sigma$ \\ \hline')
for i in range(N):
        print(r'{0} & {1:0.3f} & {2:0.3f} & {3:0.3f} & {4:0.3f}\\'.format(ssd_sat_sys[i].name,
                                                                          ssd_sat_sys[i].theta_LP[0,0],
                                                                          ssd_sat_sys[i].theta_LP[1,0],
                                                                          ssd_sat_sys[i].theta_LP[2,0],
                                                                          ssd_sat_sys[i].theta_stats['hfn_fit'].fit_result.params[1]))
print("\nNOx Sensor Measurement Results:")
print(r'$\theta_1$ & $\theta_2$ & $\theta_3$ & $\sigma$ \\ \hline')
for i in range(N):
        print(r'{0} & {1:0.3f} & {2:0.3f} & {3:0.3f} & {4:0.3f}\\'.format(iod_sat_sys[i].name,
                                                                          iod_sat_sys[i].theta_LP[0,0],
                                                                          iod_sat_sys[i].theta_LP[1,0],
                                                                          iod_sat_sys[i].theta_LP[2,0],
                                                                          iod_sat_sys[i].theta_stats['hfn_fit'].fit_result.params[1]))

if j==1:
        ref_id = 2
elif j==2:
        ref_id = 1
theta_ref_ssd = ssd_sat_sys[ref_id].theta_LP
theta_ref_iod = iod_sat_sys[ref_id].theta_LP

print("\nTest Statistics Summary:")
print(r'Test & Tw (FTIR) & Tw (NOx) \\ \hline')
[ssd_sat_sys[i].calc_Tw(theta_ref_ssd) for i in range(N)]
[iod_sat_sys[i].calc_Tw(theta_ref_iod) for i in range(N)]
for i in range(N):
        print(r'{0} & {1:0.3f} & {2:0.3f}\\'.format(ssd_sat_sys[i].name,
                                                  ssd_sat_sys[i].Tw,
                                                  iod_sat_sys[i].Tw))

print("\nData Points Summary:")
for i in range(N):
        Nssd_data = len(ssd_sat_sys[i].ssd['t'])
        Nssd_sat = len(ssd_sat_sys[i].idx)
        Niod_data = len(iod_sat_sys[i].ssd['t'])
        Niod_sat = len(iod_sat_sys[i].idx)
        print(r'{0} & {1} & {2} & {3:0.3f} & {4} & {5} & {6:0.3f}\\'.format(ssd_sat_sys[i].name,
                                                  Nssd_data,
                                                  Nssd_sat,
                                                  Nssd_sat/Nssd_data*100,
                                                  Niod_data,
                                                  Niod_sat,
                                                  Niod_sat/Niod_data*100))


# Plotting response ssd
for i in range(N):
        plt.figure(0)
        plt.plot(dat[i].ssd['t'], dat[i].ssd['eta'], label=dat[i].name, color='C'+str(i))
        plt.figure(1)
        plt.plot(ssd_sat_sys[i].ssd_ref['t'][1:], ssd_sat_sys[i].eta_pred, label=ssd_sat_sys[i].name + r' $\pm \sigma$')
        plt.fill_between(ssd_sat_sys[i].ssd_ref['t'][1:],
                         ssd_sat_sys[i].eta_pred-1*ssd_sat_sys[i].sigma_pred,
                         ssd_sat_sys[i].eta_pred+1*ssd_sat_sys[i].sigma_pred,
                         label=None,
                         color='C'+str(i),
                         alpha=0.2)
        plt.figure(2)
        plt.plot(iod_sat_sys[i].ssd_ref['t'][1:], iod_sat_sys[i].eta_pred, label=iod_sat_sys[i].name + r' $\pm \sigma$')
        plt.fill_between(iod_sat_sys[i].ssd_ref['t'][1:],
                         iod_sat_sys[i].eta_pred-1*iod_sat_sys[i].sigma_pred,
                         iod_sat_sys[i].eta_pred+1*iod_sat_sys[i].sigma_pred,
                         label=None,
                         color='C'+str(i),
                         alpha=0.2)


plt.figure(0)
plt.grid()
plt.legend()
plt.ylabel(r'$\eta$ '+uc.units['eta'])
plt.xlabel("Time [s]")
# plt.title(r'RMC Test $NO_x$ Reduction with $\pm 20$ Urea Dosing Gain Variation')
plt.savefig("./SatDetection/figs/eta_"+"dat_set"+".png", dpi=300)
plt.figure(1)
plt.grid()
plt.legend()
plt.ylabel(r'$\eta_{sat}$ '+uc.units['eta'])
plt.xlabel("Time [s]")
plt.title("FTIR Measurements")
plt.savefig("./SatDetection/figs/eta_sat_"+"dat_set"+".png", dpi=300)
plt.figure(2)
plt.grid()
plt.legend()
plt.ylabel(r'$\eta_{sat}$ '+uc.units['eta'])
plt.xlabel("Time [s]")
plt.title(r'$NO_x$ Sensor Measurements')
plt.savefig("./SatDetection/figs/eta_sat_iod_"+"dat_set"+".png", dpi=300)


plt.figure()
[ssd_sat_sys[i].temp_var() for i in range(len(ssd_sat_sys))]
plt.xlabel("Temperature [deg C]")
plt.ylabel(r'$\alpha_{sat}$'+uc.units['F'])
plt.legend(); plt.grid()
plt.savefig("./SatSysID/figs/aging_factor_ssd.png", format='png', dpi=300, transparent=True)

plt.figure()
[iod_sat_sys[i].temp_var() for i in range(len(ssd_sat_sys))]
plt.ylabel(r'$\alpha_{sat}$'+uc.units['F'])
plt.xlabel("Temperature [deg C]")
plt.legend(); plt.grid()
plt.savefig("./SatSysID/figs/aging_factor_iod.png", format='png', dpi=300, transparent=True)

for i in range(N):
        plt.figure()
        plt.plot(ssd_sat_sys[i].ssd['t'], ssd_sat_sys[i].ssd['eta'], '-', color='C0', label=r' $\eta$')
        ssd_sat_sys[i].predict_eta_sat(ssd_sat_sys[i].ssd)
        plt.plot(ssd_sat_sys[i].ssd_ref['t'][1:], ssd_sat_sys[i].eta_pred, '--', color='C1', label= r' $\eta_{sat} \pm 3\sigma_{\eta_{sat}}$')
        plt.fill_between(ssd_sat_sys[i].ssd_ref['t'][1:],
                         ssd_sat_sys[i].eta_pred-3*ssd_sat_sys[i].sigma_pred,
                         ssd_sat_sys[i].eta_pred+3*ssd_sat_sys[i].sigma_pred,
                         label=None,
                         color='C1',
                         alpha=0.2)
        plt.plot(ssd_sat_sys[i].ssd_ref['t'], ssd_sat_sys[i].ssd['F'], '--', color='C2', label=r'Mass Flow Rate F'+uc.units['F'])
        plt.plot(ssd_sat_sys[i].ssd_ref['t'], ssd_sat_sys[i].ssd['u2'], '--', color='C4', label=r'Urea Injection Rate u2 '+uc.units['u2'])
        plt.scatter(ssd_sat_sys[i].ssd['t'][1:][ssd_sat_sys[i].idx],
                    ssd_sat_sys[i].ssd['eta'][1:][ssd_sat_sys[i].idx],
                    color='C1', s=30, label="Data close to saturation")
        plt.grid()
        plt.legend()
        plt.ylabel(r'$\eta$ '+uc.units['eta'])
        plt.xlabel("Time [s]")
        plt.savefig("./SatSysID/figs/SatDetect_"+ssd_sat_sys[i].name+".png", format='png', dpi=300, transparent=True)


plt.figure()
ssd_ref = dat[-1].ssd
dg_sys_no = 1
ssd_sat_sys[dg_sys_no].predict_eta_sat(ssd_ref)
ssd_sat_sys[-1].predict_eta_sat(ssd_ref)
plt.plot(ssd_ref['t'], ssd_ref['eta'], '--', color='black', label=dat[-1].name+" data")
plt.plot(ssd_ref['t'][1:], ssd_sat_sys[dg_sys_no].eta_pred, color='C2', label=r'$\hat \eta_{sat}^{dg} \pm 2\sigma_{\eta_{sat}}$'+" using "+dat[-1].name+" inputs")
plt.fill_between(ssd_ref['t'][1:],
                 ssd_sat_sys[dg_sys_no].eta_pred-2*ssd_sat_sys[dg_sys_no].sigma_pred,
                 ssd_sat_sys[dg_sys_no].eta_pred+2*ssd_sat_sys[dg_sys_no].sigma_pred,
                 label=None,
                 color='C2',
                 alpha=0.2)
plt.plot(ssd_ref['t'][1:], ssd_sat_sys[-1].eta_pred, color='C3', label=r'$\hat \eta_{sat}^{aged} \pm 2\sigma_{\eta_{sat}}$' +" using "+dat[-1].name+" inputs")
plt.fill_between(ssd_ref['t'][1:],
                 ssd_sat_sys[-1].eta_pred-2*ssd_sat_sys[-1].sigma_pred,
                 ssd_sat_sys[-1].eta_pred+2*ssd_sat_sys[-1].sigma_pred,
                 label=None,
                 color='C3',
                 alpha=0.2)
plt.xlabel("Time [s]");
plt.ylabel(r'$\eta_{sat}$ '+uc.units['eta'])
plt.legend()
plt.grid()
plt.savefig("./SatSysID/figs/AgingDiff.png", format='png', dpi=300, transparent=True)


plt.show()
