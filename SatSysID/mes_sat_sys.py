# Saturated system analysis for Messilla Valley truck data
import numpy as np
from DataProcessing.TruckData import drive_cycles as dc
import matplotlib.pyplot as plt
from SatSysID import SatSysID_funcs as sf
from SatSysID.SatSysID_methods import SatSys_ssd
from DataProcessing.TruckData import unit_convs as uc
import pickle as pkl

trk = 3
trk_names = ['adt', 'mes', 'wer', 'trw']
dg_trk = dc.DriveCycle(0, trk, gap=60)
ag_trk = dc.DriveCycle(1, trk, gap=60)

Max_data_Sets = 10
Ndg = min(Max_data_Sets, dg_trk.N_dc)
Nag = min(Max_data_Sets, ag_trk.N_dc)

dg_ssd = [dg_trk.drive_cycles[str(j)] for j in range(Ndg)]
ag_ssd = [ag_trk.drive_cycles[str(j)] for j in range(Nag)]

dg_ssd_satSys = [SatSys_ssd(dg_ssd[i], dg_trk.name + "_"+ str(i)) for i in range(Ndg)]
ag_ssd_satSys = [SatSys_ssd(ag_ssd[i], ag_trk.name + "_"+ str(i)) for i in range(Nag)]

print("\nData Points Summary Full Data Set:")
print(r'Test & Total Data Points & Saturated Data Points & \% Saturated Data \\ \hline')
for i in range(Ndg):
        Nssd_data = len(dg_ssd_satSys[i].ssd['t'])
        Nssd_sat = len(dg_ssd_satSys[i].idx)
        print(r'{0} & {1} & {2} & {3:0.3f} \\'.format(dg_ssd_satSys[i].name,
                                                  Nssd_data,
                                                  Nssd_sat,
                                                  Nssd_sat/Nssd_data*100))
for i in range(Nag):
        Nssd_data = len(ag_ssd_satSys[i].ssd['t'])
        Nssd_sat = len(ag_ssd_satSys[i].idx)
        print(r'{0} & {1} & {2} & {3:0.3f} \\'.format(ag_ssd_satSys[i].name,
                                                  Nssd_data,
                                                  Nssd_sat,
                                                  Nssd_sat/Nssd_data*100))

## Removing data sets with insufficient saturation data
def remove_insufficient_data(ssd_satSys_list, min_data_points=150):     # , min_data_ratio=0.01):
    """ Removes SatSys_ssd objects with insufficient saturation data points """
    filtered_list = []
    for sys in ssd_satSys_list:
        if len(sys.idx) >= min_data_points:
                # and (len(sys.idx)/len(sys.ssd['t'])) >= min_data_ratio:
            filtered_list.append(sys)
    return filtered_list

if trk==2:
        min_data_points = 120
        # min_data_ratio = 0.012
else:
        min_data_points = 150
        # min_data_ratio = 0.02
dg_ssd_satSys = remove_insufficient_data(dg_ssd_satSys, min_data_points=min_data_points)
ag_ssd_satSys = remove_insufficient_data(ag_ssd_satSys, min_data_points=min_data_points)
Ndg = len(dg_ssd_satSys)
Nag = len(ag_ssd_satSys)

dg_ref = np.argmax([len(dg_ssd_satSys[i].idx) for i in range(Ndg)])
dg_theta_ref = dg_ssd_satSys[dg_ref].theta_LP

for i in range(Ndg):
        dg_ssd_satSys[i].predict_eta_sat(dg_ssd_satSys[dg_ref].ssd)
        dg_ssd_satSys[i].calc_Tw(dg_theta_ref)
for i in range(Nag):
        ag_ssd_satSys[i].predict_eta_sat(dg_ssd_satSys[dg_ref].ssd)
        ag_ssd_satSys[i].calc_Tw(dg_theta_ref)

ag_Tw = [sys.Tw for sys in ag_ssd_satSys]
dg_Tw = [sys.Tw for sys in dg_ssd_satSys]


print("\nNOx Sensor Measurement Results:")
print(r'$\theta_1$ & $\theta_2$ & $\theta_3$ & $\sigma$ \\ \hline')
for i in range(Ndg):
        print(r'{0} & {1:0.3f} & {2:0.3f} & {3:0.3f} & {4:0.3f}\\'.format(dg_ssd_satSys[i].name,
                                                                          dg_ssd_satSys[i].theta_LP[0,0],
                                                                          dg_ssd_satSys[i].theta_LP[1,0],
                                                                          dg_ssd_satSys[i].theta_LP[2,0],
                                                                          dg_ssd_satSys[i].theta_stats['hfn_fit'].fit_result.params[1]))
for i in range(Nag):
        print(r'{0} & {1:0.3f} & {2:0.3f} & {3:0.3f} & {4:0.3f}\\'.format(ag_ssd_satSys[i].name,
                                                                          ag_ssd_satSys[i].theta_LP[0,0],
                                                                          ag_ssd_satSys[i].theta_LP[1,0],
                                                                          ag_ssd_satSys[i].theta_LP[2,0],
                                                                          ag_ssd_satSys[i].theta_stats['hfn_fit'].fit_result.params[1]))
print("\nTest Statistics Summary:")
print(r'Test & Tw & $N_{sat}$ & $\% \sfrac{N_{sat}}{N} $ \\ \hline')
for i in range(Ndg):
        Nssd_sat = len(dg_ssd_satSys[i].idx)
        Nssd = len(dg_ssd_satSys[i].ssd['t'])
        print(r'{0} & {1:0.3f} & {2} & {3:0.3f}\\'.format(dg_ssd_satSys[i].name,
                                         dg_ssd_satSys[i].Tw,
                                         Nssd_sat,
                                         Nssd_sat/Nssd*100))
print(r'\hline')
for i in range(Nag):
        Nssd_sat = len(ag_ssd_satSys[i].idx)
        Nssd = len(ag_ssd_satSys[i].ssd['t'])
        print(r'{0} & {1:0.3f} & {2} & {3:0.3f}\\'.format(ag_ssd_satSys[i].name,
                                         ag_ssd_satSys[i].Tw,
                                         Nssd_sat,
                                         Nssd_sat/Nssd*100))

# Pickling the Tw and Nsat data
with open('./SatSysID/pkl_files/'+trk_names[trk]+'.pkl', 'wb') as f:
        pkl.dump({'dg_Tw': [dg_ssd_satSys[i].Tw for i in range(Ndg)],
                   'dg_Nsat': [len(dg_ssd_satSys[i].idx) for i in range(Ndg)],
                   'ag_Tw': [ag_ssd_satSys[i].Tw for i in range(Nag)],
                   'ag_Nsat': [len(ag_ssd_satSys[i].idx) for i in range(Nag)]},
                 f)

plt.figure()
plt.plot(ag_ssd[0]['t'], ag_ssd[0]['eta'], '--', color='black')
for i in range(Nag):
        ag_ssd_satSys[i].predict_eta_sat(ag_ssd[0])
        plt.plot(ag_ssd[0]['t'][1:], ag_ssd_satSys[i].eta_pred, '.', color='C'+str(i), label="ag_sat"+str(i))
for i in range(Ndg):
        dg_ssd_satSys[i].predict_eta_sat(ag_ssd[0])
        plt.plot(ag_ssd[0]['t'][1:], dg_ssd_satSys[i].eta_pred, '-.', color='C'+str(i), label="dg_sat"+str(i))
plt.xlabel("Time [s]");
plt.ylabel(r'$\eta_{sat}$ '+uc.units['eta'])
plt.title(ag_ssd_satSys[0].name)
plt.legend(); plt.grid(); plt.show()



plt.figure()
plt.hist(dg_Tw, label=dg_trk.name, bins=100)
plt.hist(ag_Tw, label=ag_trk.name, bins=100)
plt.legend()
plt.ylabel("No. of Drive Segments")
plt.xlabel("Value of Test Statistic (Tw)")
plt.show()

plt.figure()
[ag_ssd_satSys[i].temp_var() for i in range(Nag)]
[dg_ssd_satSys[i].temp_var() for i in range(Ndg)]
plt.legend(); plt.grid(); plt.show()


for i in range(Ndg):
        plt.figure()
        plt.plot(dg_ssd_satSys[i].ssd['t'], dg_ssd_satSys[i].ssd['eta'], label=dg_ssd_satSys[i].name, color='C1')
        dg_ssd_satSys[i].predict_eta_sat(dg_ssd_satSys[i].ssd)
        plt.plot(dg_ssd_satSys[i].ssd_ref['t'][1:], dg_ssd_satSys[i].eta_pred, label=dg_ssd_satSys[i].name + r' $\pm \sigma$', color='C0')
        plt.scatter(dg_ssd_satSys[i].ssd['t'][1:][dg_ssd_satSys[i].idx],
                    dg_ssd_satSys[i].ssd['eta'][1:][dg_ssd_satSys[i].idx],
                    color='C2', s=30)
        plt.grid()
        plt.legend()
        plt.ylabel(r'$\eta$ '+uc.units['eta'])
        plt.xlabel("Time [s]")
for i in range(Nag):
        plt.figure()
        plt.plot(ag_ssd_satSys[i].ssd['t'], ag_ssd_satSys[i].ssd['eta'], label=ag_ssd_satSys[i].name, color='C1')
        ag_ssd_satSys[i].predict_eta_sat(ag_ssd_satSys[i].ssd)
        plt.plot(ag_ssd_satSys[i].ssd_ref['t'][1:], ag_ssd_satSys[i].eta_pred, label=ag_ssd_satSys[i].name + r' $\pm \sigma$', color='C0')
        plt.scatter(ag_ssd_satSys[i].ssd['t'][1:][ag_ssd_satSys[i].idx],
                    ag_ssd_satSys[i].ssd['eta'][1:][ag_ssd_satSys[i].idx],
                    color='C2', s=30)
        plt.grid()
        plt.legend()
        plt.ylabel(r'$\eta$ '+uc.units['eta'])
        plt.xlabel("Time [s]")

plt.show()
