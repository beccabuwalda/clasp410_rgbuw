import numpy as np
from scipy import interpolate
from scipy.sparse import spdiags
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt


#Make grid
dx = 1e3 #resolution for x-direction this is 1 km
dy = 1e3 #Resolution for y-direction this is 1 km
Lx = 20e3 #Length of domain in x-direction
Ly = 10e3 #Length of domain in y-direction

#Discretize in x and y direction
x = np.arange(0,Lx+dx,dx) 
y = np.arange(0,Ly+dy, dy)

#making reduced interior to define K matrix interior (minus boundary conditions)
Nx = len(x)-2
Ny = len(y)-2

well_info = (
    [0, 0, 967], #x easting meters, y northing meters, hydropotential m^2/s^2
    [0, 3e3, 985],
    [0, 6e3, 1000],
    [0, 8e3, 990],
    [20e3, 1e3, 965],
    [20e3, 4e3, 995],
    [20e3, 9e3, 970]
)

#make arrays of left and right side well sites and their hydropotentials
wells_left = [np.array([0,3,6,8])*1e3, np.array([967, 985,1000,990])]
wells_right=[np.array([1,4,9])*1e3, np.array([965, 995, 970])]

#finding the hydropotentials filled in on left and right sides

potential_left = interpolate.interp1d(wells_left[0], wells_left[1], kind='linear',fill_value="extrapolate") (y)
potential_right = interpolate.interp1d(wells_right[0], wells_right[1], kind='linear', fill_value="extrapolate") (y)
print(f"this is left {potential_left}")
print(f"this is right {potential_right}")

#Added by Makayla!! :)
#finding hydropotentials on top and bottom, added my Makayla as in class partner assignment
potential_top = interpolate.interp1d(np.array([x[0], x[-1]]), np.array([potential_left[-1], potential_right[-1]]), 
                                    kind='linear',fill_value="extrapolate") (x)
potential_bottom = interpolate.interp1d(np.array([x[0], x[-1]]), np.array([potential_left[0], potential_right[0]]),
                                    kind='linear',fill_value="extrapolate") (x)
print(f"this is bottom {potential_bottom}")
print(f"this is top {potential_top}")

#defining my second order K matrix for both x and y (2D) and the L identity matrix
K_format_x =[(np.ones(Nx)*-2), np.ones(Nx), np.ones(Nx)] #setting up series of -2 for all interior values minus the boundary conditions in x
K_format_y =[(np.ones(Ny)*-2), np.ones(Ny), np.ones(Ny)] #setting up series of -2 for all interior values minus the boundary condutuibs in y

Dxx = spdiags(K_format_x,[0,-1,1], Nx, Nx)/(dx**2) 
Dyy = spdiags(K_format_y,[0,-1,1], Ny, Ny)/(dy**2)

#use nx and ny (number of interior points) for the indentity matrices
L = (sp.kron(sp.eye(Nx), Dyy)) + (sp.kron(Dxx, sp.eye(Ny))) #my 1D vector is stacked column by column varying y fastest, then x to match later to Fortran left right top bottom
print("this is my L00", L[0,0])
print("this is my L01", L[0,1])
print("this is my L02", L[0,2])
print("this is my L10", L[1,0])

#creating a 2D array for the interior of the shape (Ny, Nx)
'''
rhs_array (Dirichlet Boundary Conditions) = right hand side forcing terms
in steady state groundwater flow without internal sources or sinks, the hydropotential satisfies Laplace's Eq.
we move known boundary values to the right hand side with a negative sign, divided by dx**2 or dy**2

L identity matrix * hydropotential = right hand side (forcings we already know)
'''
[X, Y] = np.meshgrid(x, y)

#create a dummy array pf values of "forcing" for each of our nodes
rhs_array = np.zeros((Ny, Nx)) #same size as my unknowns len-2

#subtract boundary contributions (interior indices are 1:-1 of the full boundary arrays)
#Left and right boundaries (affect x = 0 and x = -1 columns of the interior)
rhs_array[:, 0] = potential_left[1:-1] / dx**2
rhs_array[:, Nx-1] = potential_right[1:-1] / dx**2

#bottom and top boundaries (affect y = 0 and y = -1 rows of interior)
rhs_array[0, :] = rhs_array[0,:] + potential_bottom[1:-1] / dy**2
rhs_array[Ny-1, :] = rhs_array[Ny-1,:] + potential_top[1:-1] / dy**2

print(f"this is my right hand side array before flattening it {rhs_array}")

#now, we need to flatten these boundary conditions to match kron(I_Nx, Dyy) + kron(Dxx, I_Ny)
rhs_array = rhs_array.ravel(order='F') #stretching grid out into giant column vector

print("first rhs 10 elements", rhs_array[0:20])

#Solving for hydropotential

#1. Solve for the linear system L * Phi interior = rhs_array 
hydro_interior_flat = -sp.linalg.spsolve(L, rhs_array)

#2. Now we need to take our flattened product and reshape it back to 2D system using Fortran order 'F' to match the product
hydro_interior = hydro_interior_flat.reshape((Ny, Nx), copy=False, order='F')

plt.contourf(hydro_interior)
plt.show()


#Reconstruct the full 2D hydropotential grid including boundaries
hydro = np.zeros((len(y), len(x)))
hydro[1:-1, 1:-1] = hydro_interior
hydro[:, 0] = potential_left
hydro[:, -1] = potential_right
hydro[0, :] = potential_bottom
hydro[-1, :] = potential_top

dhydro_dy, dhydro_dx = np.gradient(hydro, dy, dx)

g = 9.81
vx = -(0.125/g)*dhydro_dx
vy = -(0.125/g)*dhydro_dy

plt.clf()
c=plt.contourf(X/1e3, Y/1e3, hydro)
cs=plt.contour(X/1e3, Y/1e3, hydro, levels=5, colors='k')
plt.gca().clabel(cs, inline=True, fontsize=9, fmt='%g')
plt.colorbar(c, label=r'Hydropotential Phi')
plt.quiver(X/1e3, Y/1e3, vx, vy, color='white', alpha=0.8)
plt.plot([7.0, 15.2], [0,0], 'r-', linewidth=5, label='Municipal Well')
plt.scatter([2.5], [7.5], color='yellow', edgecolor='black',zorder=5, label='Spill Site')
plt.xlabel('Distance (km)')
plt.ylabel('Distance (km)')
plt.legend(loc='upper right')
plt.title('Steady-State Hydropotential and Groundwater Flow Direction\n(before introducing speed uncertainty)')
plt.show()

#3. Compute gradients of Phi (hydro, hydropotential) (note: np.gradient returns [dPhi/dy, dPhi/dx])
dhydro_dy, dhydro_dx =  np.gradient(hydro, dy, dx)
#[hydro = our full array of hydropotentials, 1e3 m resolution in x direction, 1e3 m resolution in y direction], we want to make a gradient of moving hydropotential (e.g., hydroconductivity, relative to porous material) in our space at a 1000 m resolution


#plume advection and uncertainty in hydroconductivity analysis 
def track_plume(K_h, dt=60, max_days=20000):
    '''
    Advects a particle from the spill site (2.5 km, 7.5 km) until it reaches
    the bottom boundary (y <= 0) or exits the domain.
    --------------------------------------------------------
    inputs:
    --------------------------------------------------------
    K_h : [0.05, 0.2] m/sm range of uncertainty, hydraulic conductivity, how easily a fluid moves through soil, rock, or other porous grains under a hydraulic gradient
    dt : time step size
    max_days: 20000
    -------------------------------------------------------
    returns:
    at each time step t of time step width dt = 60:
    path_x: direction particle moves in x, to x location
    path_y:  direction particle moves in y, to y location
    -------------------------------------------------------

    '''
    g = 9.81 #m/s^2 gravity

    #Darcy law velocity components (m/s) 
    vx = -(K_h / g) * dhydro_dx
    vy = -(K_h / g) * dhydro_dy

    #Create continous interpolators for velocity across the domain
    interp_vx = interpolate.RegularGridInterpolator((y, x), vx, bounds_error=False, fill_value=None)
    interp_vy = interpolate.RegularGridInterpolator((y, x), vy, bounds_error=False, fill_value=None)

    #Starting location of dioxane spill (meters)
    px, py = 2.5e3, 7.5e3
    path_x, path_y = [px], [py]

    t = 0.0
    max_time = max_days * 86400.0

    while t < max_time:
        #check if plume reached the bottom boundary (y<= 0)
        if py <= 0:
            break
        #stop if plume exits left, right, or top boundaries
        if px < 0 or px > Lx or py > Ly:
            break

        #current velocity at particle location
        u = interp_vx([[py, px]])[0]
        v = interp_vy([[py, px]])[0]

        #forward euler step (x_new = x_old + v * dt)
        px += u * dt
        py += v * dt
        t += dt

        path_x.append(px)
        path_y.append(py)
    return np.array(path_x), np.array(path_y), t

#Run for lower bound, midpoint, and upper bound of hydraulic conductivity (0.05 - 0.2 m/s)
K_values = [0.05, 0.125, 0.20]
results = {}

for K_val in K_values:
    px_arr, py_arr, arrival_sec = track_plume(K_val, dt = 3600, max_days=50000)
    arrival_days = arrival_sec / 86400 #converting seconds to days
    final_x_km = px_arr[-1] / 1e3 #final x meters converted to km
    final_y_km = py_arr[-1] / 1e3 #final y meters converted to km
    results[K_val] = (px_arr, py_arr, arrival_days, final_x_km)

    in_well = (7.0 <= final_x_km <= 15.2) and (py_arr[-1] <= 0) #did the plume make it into the municipial well?
    print(f"K_h = {K_val:.3f} m/s // Arrival Time: {arrival_days:.2f} days ({arrival_sec/3600:.1f} hrs) // "
          f"Exit (X,Y): {final_x_km:.2f}, {final_y_km:.2f} km // Hits Municipal Well: {in_well}")


#Plotting hydroconductivitiy scenarios from worst to best
g = 9.81
dt = 60
plt.figure(figsize=(15,4.5))


#LOOP THRU HYDRAULIC CONDUCTIVITY SCENARIOS (0.05, 0.125, AND 0.20 m/s)
for i, K_val in enumerate(K_values):
    #activate the (i+1)-th subplot in a 1-row by 3-column grid
    plt.subplot(1, 3, i+1)

    #1. plot filled hydropotential contours and black contour lines (from earlier)
    c = plt.contourf(X/1e3, Y/1e3, hydro)
    cs = plt.contour(X/1e3, Y/1e3, hydro, levels=5, colors='k')
    plt.clabel(cs, inline=True, fontsize=8, fmt='%g')

    #2. computing darcy velocity components (m/s) for this scenario's K_h
    vx = -(K_val / g) *dhydro_dx
    vy = - (K_val / g) *dhydro_dy
    #plot velocity direction / magnitude with quiver arrows
    plt.quiver(X/1e3, Y/1e3, vx, vy, color='white', scale=1.5e-3)

    #3. Unpack stored trajectory coordinates (m) and total arrival time (days) for this K_h
    px_km, py_km, days, _ = results[K_val]

    # Calculate exact index spacing for 1,000 days regardless of what dt was used
    step_1000_days = max(1, int(len(px_km) * (1000.0 / days)))

    #plotting the plume path (converted from m to km)
    plt.plot(px_km/1e3, py_km/1e3, 'r-', linewidth=2, label='Plume Path')

    #plotting milestone dots every 1,000 days to see how quickly the plume is traveling over space and time (1,000 days, 24,000 steps since dt = 3,600 s = 1 hr)
    plt.scatter(px_km[::step_1000_days]/1e3, py_km[::step_1000_days]/1e3, color='cyan',s=20,label='1,000-day steps')

    #highlightiting municipal well
    plt.plot([7.0, 15.2], [0,0], 'r-', linewidth=5, label='Municipal Well')

    #marking initial dioxane spill location
    plt.scatter([2.5], [7.5], color='yellow', edgecolor='black', label='Spill Site')

    #add panel title with K_h value and roudned arrival time, plus x axes labels
    plt.title(f'K_h = {K_val} m/s ({days: .0f} days)')
    plt.xlabel('Distance (km)')
    if i == 0:
        plt.ylabel('Distance (km)') #show y-label axis only on the leftmost panel
    if i == 2:
        plt.legend(loc='upper right', fontsize=8) #show legend on 3rd rightmost panel

#add colorbar, adjust subplot spacing so no labels overlap.
plt.colorbar(c, label='Hydropotential (m^2/s^2)')
plt.tight_layout()
plt.show()
#Added by Makayla!! :)

potential_top = interpolate.interp1d(np.array([x[0], x[-1]]), np.array([potential_left[0], potential_right[0]]), 
                                     kind='linear',fill_value="extrapolate") (x)
potential_bottom = interpolate.interp1d(np.array([x[-1], x[-1]]), np.array([potential_left[-1], potential_right[-1]]),
                                         kind='linear',fill_value="extrapolate") (x)
