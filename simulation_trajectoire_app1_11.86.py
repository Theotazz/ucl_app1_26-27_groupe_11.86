#simulation du groupe 11.86

import numpy as np
import matplotlib.pyplot as plt


#1.paramètres

g=9.81
m=3.290
f_d =1.2744 #1.16212 avec m = 3.0
d=15.0
L=15.5
h1=4.25
h2=h1-2.75
m_cadeau=0.03

x_cible=[2.5,4.5,6.5,8.5,10.5,12.5]

t_sim = 20.0 
dt=0.001

coeff_lissage = 11 #coefficient de lissage pour la vitesse et accélération des donneés de tracker, à garder entre 5-11 pour ne pas déformer les données


#2.équations découlant de ces paramètres

h=h2-h1
f=np.sqrt(d**2+h**2)
a=L/2
b=np.sqrt((L**2-f**2)/4)
alpha=np.arctan2(h, d) #np.arctan2 car il y a 2 paramètres


#3.équations du mouvement en (u,v)

def v(u) : #on définit v en fonction de u
    return -b*np.sqrt(1-(u**2/a**2))
def dv(u) : #on définit v prime en fonction de u
    return (b*u)/(a**2*np.sqrt(1-(u**2/a**2)))
def ddv(u) : #on définit v seconde en fonction de u
    return (b/a**2)*(1-(u**2/a**2))**(-3/2)
def u_ddot(u, u_dot) : #on définit u_doubledot en fonction de u et de u_dot
    return -((u_dot**2)*(dv(u)*ddv(u))/(1+(dv(u))**2)) -(u_dot*(f_d/m)) -(g*((np.sin(alpha)+dv(u)*np.cos(alpha))/(1+dv(u)**2)))


#4.Discrétisation (Avec méthode d'Euler)

t=np.arange(0,t_sim+dt,dt)
'''
Cette ligne sert à créer un t d'un longueur t0=0, t1=dt, t2=2*dt,...,t_sim=60s
pour ensuite créer un tableau vide pour u et u_dot de la même longueur que t
et donc la même longueur que la simulation
'''
u=np.zeros_like(t) #on crée un tableau vide de longueur t pour accueillir les valeurs de u
u_dot=np.zeros_like(t) #pareil que la ligne au dessus mais pour u_dot

u[0]=-f/2 #on démarre à P1
u_dot[0] = 0.0 #on démarre sans vitesse initiale

t_fin = len(t)-1
fin_atteinte = False

'''
On a une fonction u_ddot en fonction de u et de u_dot qui n'est pas analytique,
l'idée est de calculer u et u_dot à chaque instant t0, t1, t2,..., t_sim
ce qui va nous donner des valeurs à entrer dans la fonction u_ddot.
On fait cela par récurrence avec la méthode d'Euler,
on sait que u_ddot = (u_dot[k+1]-u_dot[k])/delta_t par le principe de dérivée,
en arrangeant cela nous donne u_dot[k+1] = u_dot[k] + delta_t * u_ddot[k].
Ici delta_t = dt pour rendre la simulation accurate au maximum
'''

for i in range(len(t)-1) :
    u_dot[i+1] = u_dot[i] + dt * u_ddot(u[i], u_dot[i])
    u[i+1] = u[i] + dt * u_dot[i+1]
    if abs(u[i+1]) >= 0.999*a : #on ne met pas abs == a car abs(u[i+1]) est décimal et n'atteint jamais 'a' pile
        t_fin = i+1
        fin_atteinte = True
        break


#5.tableau des données

t=t[:t_fin+1] #on coupe le tableau lorsqu'on est arrivés au bout de l'ellipse
u=u[:t_fin+1] #pareil qu'au dessus pour u
u_dot=u_dot[:t_fin+1] #pareil pour u_dot
u_ddot_tab=u_ddot(u, u_dot) #on crée un tableau pour u_ddot sinon matplotlib ne sait pas l'interpréter

print("   t        u         u_dot     u_ddot")
for k in range(0, len(t), 50): #on print une ligne sur 1000 car il peut y avoir 600.000 itérations
    print(f"{t[k]:8.3f} {u[k]:8.3f} {u_dot[k]:9.3f} {u_ddot_tab[k]:9.3f}") #on impose un format dans le print pour la lisibilité

if fin_atteinte :
    print(f"Bout de l'ellipse atteint à t = {t[t_fin]:.3f} s")
else :
    print("Le bout de l'ellipse n'est pas atteint durant la simulation.")


#6.de (u,v) vers (x,y)

'''
Le repère (u,v) est le repère (x,y) translaté en x de d/2 et en y de h2+h/2
et ayant subi une rotation d'angle alpha.
Pour obtenir le repère(x,y) il suufit donc juste de défaire ces translations et cette rotation.
L'équation de x et de y en fonction de u et v nous est donnée dans le correctif de l'annexe H1
'''

def x(u) :
    return d/2 + u*(d/f) - v(u)*(h/f)
def y(u) :
    return h1 + h/2 + u*(h/f) + v(u)*(d/f)

x_tab =x(u)
y_tab = y(u)


#7.équations de largages de cadeaux

'''
Il nous faut la vitesse en x et en y pour pouvoir utiliser plus tard les équations de la balistique,
pour cela on dérive par rapport au temps x(u) et y(u) avec l'équation v_dot=dv*u_dot
'''

x_dot=u_dot*((d/f) - dv(u)*(h/f))
y_dot=u_dot*((h/f) + dv(u)*(d/f))
x_ddot = u_ddot_tab*((d/f) - dv(u)*(h/f)) - (u_dot**2)*ddv(u)*(h/f) #on calcule les accélérations aussi pour les grpahiques
y_ddot = u_ddot_tab*((h/f) + dv(u)*(d/f)) + (u_dot**2)*ddv(u)*(d/f)

'''
Au moment du largage, le cadeau est à la même position et la même vitesse que le téléphérique,
ce qui donne :
'''

x_0cadeau=x_tab
y_0cadeau=y_tab
x_dot0cadeau=x_dot
y_dot0cadeau=y_dot

'''
On veu savoir quelle est la distance parcourue en x par le cadeau entre le moment du largage et le moment où il touche le sol,
pour cela on a la relation distance = vitesse * temps, ici la distance est la distance horizontale parcourue entre le largage
du cadeau et son point d'aterrisage, la vitesse est celle du téléphérique, le temps est la duréée de la chute du cadeau
pour cela on utilise les équations de la ballistique x(t), y(t) en remplaçant t par t_chute.
Ici je définis t_chute avec x_atterrissage et y_atterrissage pour que le code fonctionne mais je détermine t_chute à partir de y(t_chute) = 0.
'''

t_chute = (y_dot0cadeau + np.sqrt(y_dot0cadeau**2 + 2*g*y_0cadeau)) / g
x_chute = x_0cadeau + x_dot0cadeau * t_chute
y_chute = y_0cadeau + y_dot0cadeau * t_chute - (g * t_chute**2)/2

'''
Le but maintenant est de comparer un x_chute (qui est x_atterrissage à t_chute) avec les x_cible définis à chaque pas de temps,
si x_chute est assez proche de x_cible, on retourne un temps de largage.
'''

j_largage = [] #on crée un tableau vide pour accueiillir les indices qui satisferont le largage assez proche de la cible

for cible in x_cible :
    if cible < x_chute.min() or cible > x_chute.max() : 
        print(f"Cible x = {cible} m non atteignable")
        continue #on passe à la cibl suivante
    j = np.argmax(x_chute >= cible)
    j_largage.append(j)

print("")
print("cadeau   t_largage   x_largage   y_largage   x_impact   x_cible")
for n in range(len(j_largage)) :
    j = j_largage[n]
    print(f"{n+1:6d} {t[j]:10.3f} {x_tab[j]:11.3f} {y_tab[j]:11.3f} {x_chute[j]:10.3f} {x_cible[n]:9.2f}")


#8.energies avec (x,y)

def E_cin(x_dot, y_dot) :
    return (1/2) * m * ((x_dot)**2+(y_dot)**2)

def E_pot(y_tab) :
    return m * g * y_tab


E_cin_tab = E_cin(x_dot, y_dot)
E_pot_tab = E_pot(y_tab)
E_tot_tab = E_cin_tab + E_pot_tab


#9.tracker

'''
on crée une liste vide pour les t, x, y , x_dot, y_dot, x_ddot et y_ddot expérimentaux, on ouvre le fihier qu'on lit ligne par ligne, on retire les retours
à la ligne et on coupe à chaque virgule et on garde que les lignes complètes qu'on append à la liste souhaitée
'''

t_exp = []
x_exp = []
y_exp = []
x_dot_exp = []
y_dot_exp = []
x_ddot_exp = []
y_ddot_exp = []

with open("tracker_02_12_26.txt", "r") as file:
    lignes = file.readlines()

for ligne in lignes : #normalement il y a une entête dans le fichier csv, je l'ai retirée pour plus de facilités
    valeurs = ligne.strip().replace(",", ".").split(";")
    if len(valeurs) >= 7 and '' not in valeurs[:7] : #si il y a bien 7 données sur la ligne et u'une d'entre elle n'est pas vide
        t_exp.append(float(valeurs[0]))
        x_exp.append(float(valeurs[1]))
        y_exp.append(float(valeurs[2]))
        x_dot_exp.append(float(valeurs[3]))
        y_dot_exp.append(float(valeurs[4]))
        x_ddot_exp.append(float(valeurs[5]))
        y_ddot_exp.append(float(valeurs[6]))

t_exp = np.array(t_exp)#on transforme en tableau pour pouvoir les plot plus tard
x_exp = np.array(x_exp)
y_exp = np.array(y_exp)
x_dot_exp = np.array(x_dot_exp)
y_dot_exp = np.array(y_dot_exp)
x_ddot_exp = np.array(x_ddot_exp)
y_ddot_exp = np.array(y_ddot_exp)

y_exp = -y_exp
y_dot_exp = -y_dot_exp
y_ddot_exp = -y_ddot_exp


'''
cette fonction de lissage a été obtenue avec l'ia car je ne trouvais pas comment faire à part refaire une vidéo plus propre
or, la vidéo mise dans tracker a été tournée durant la dernière période de tests disponible
'''


def lisser(tab, n) :
    fenetre = np.ones(n)
    somme = np.convolve(tab, fenetre, mode="same")                  #somme des voisins (les absents comptent pour 0)
    nombre = np.convolve(np.ones_like(tab), fenetre, mode="same")   #nombre de voisins réellement présents
    return somme / nombre

x_lisse = lisser(x_exp, coeff_lissage)
y_lisse = lisser(y_exp, coeff_lissage)

x_dot_exp = np.gradient(x_lisse, t_exp)
y_dot_exp = np.gradient(y_lisse, t_exp)
x_ddot_exp = np.gradient(lisser(x_dot_exp, coeff_lissage), t_exp)
y_ddot_exp = np.gradient(lisser(y_dot_exp, coeff_lissage), t_exp)


#10.rendement

''' 
Pour décomposer le rendement en up et down il faut déterminer le point ou y est minimal,
ensuite on fait le rendement à gauche de cet indice ([1;y_min]) et le rendement à droite ([y_min:dernier_indince])

J'ai testé mon code avec rdmnt_gauche[1:y_min] = - (E_cin_tab[1:y_min] - E_cin_tab[0])/(E_pot_tab[1:y_min] - E_pot_tab[0]),
mais le graph moontre un rendement qui monte. Après recherche, j'ai appris que ce n'est pas normal et que cela se passe car dans les premiers pas,
vu que la récurrence avec Euler est une approximation, en réalité mon mobile parcourt 0.5* a *dt^2 alors que la récurrence le fait avancer de a*dt^2,
je choisis donc d'ignorer les 60 premiers pas d'où [60:y_min]
'''

y_min = np.argmin(y_tab) 


rdmnt_gauche = np.zeros_like(t)
rdmnt_droite = np.zeros_like(t)

rdmnt_gauche[60:y_min] = - (E_cin_tab[60:y_min] - E_cin_tab[0])/(E_pot_tab[60:y_min] - E_pot_tab[0]) #on calcule le rendement de 0 à y_min
rdmnt_droite[y_min+1:] = - (E_pot_tab[y_min+1:] - E_pot_tab[y_min])/(E_cin_tab[y_min+1:] - E_cin_tab[y_min]) #on va à partir de y_min+1 à la fin car inon on a 0/0


#11.graphiques de u(t), u_dot(t), u_ddot(t), energies et rendement

fig, graph=plt.subplots(3, 3, figsize=(10,10))
graph = graph.flatten()


graph[0].plot(t, x_tab, label = "Simulation")
graph[0].plot(t_exp, x_exp, label = "Mesures")
graph[0].set_xlabel("t [s]")
graph[0].set_ylabel("x [m]")
graph[0].set_title("Position (x) en fct de t")

graph[1].plot(t, x_dot, label = "Simulation")
graph[1].plot(t_exp, x_dot_exp, label = "Mesures")
graph[1].set_xlabel("t [s]")
graph[1].set_ylabel("x_dot [m/s]")
graph[1].set_title("Vitesse (x_dot) en fct de t")

graph[2].plot(t, x_ddot, label = "Simulation")
graph[2].plot(t_exp, x_ddot_exp, label = "Mesures")
graph[2].set_xlabel("t [s]")
graph[2].set_ylabel("x_ddot [m/s^2]")
graph[2].set_title("Accélération (x_ddot) en fct de t")

graph[3].plot(t, y_tab, label = "Simulation")
graph[3].plot(t_exp, y_exp, label = "Mesures")
graph[3].set_xlabel("t [s]")
graph[3].set_ylabel("y [m]")
graph[3].set_title("Position (y) en fct de t")

graph[4].plot(t, y_dot, label = "Simulation")
graph[4].plot(t_exp, y_dot_exp, label = "Mesures")
graph[4].set_xlabel("t [s]")
graph[4].set_ylabel("y_dot [m/s]")
graph[4].set_title("Vitesse (y_dot) en fct de t")

graph[5].plot(t, y_ddot, label = "Simulation")
graph[5].plot(t_exp, y_ddot_exp, label = "Mesures")
graph[5].set_xlabel("t [s]")
graph[5].set_ylabel("y_ddot [m/s^2]")
graph[5].set_title("Accélération (y_ddot) en fct de t")

graph[6].plot(t, E_cin_tab, label = "Energie cinétique", color = "blue")
graph[6].plot(t, E_pot_tab, label = "Energie potentielle", color = "red")
graph[6].plot(t, E_tot_tab, label = "Energie totale", color = "green")
graph[6].set_xlabel("t [s]")
graph[6].set_ylabel("Energies [J]")
graph[6].set_title("Energies en fct de t")
graph[6].legend()

graph[7].plot(t[60:y_min], rdmnt_gauche[60:y_min], label = "Rendement en descente", color = "blue")
graph[7].plot(t[y_min:], rdmnt_droite[y_min:], label = "Rendement en montée", color="red")
graph[7].set_xlabel("t [s]")
graph[7].set_ylabel("Rendement [pas d'unités]")
graph[7].set_title("Rendements en fct de t")
graph[7].legend()

for axis in graph[:8]:
    axis.grid(True)
    axis.legend()

#12.représentation visuelle

u_ellipse = np.linspace(-a, a, 20)
ell_haut = b*np.sqrt(1-(u_ellipse**2/a**2))
ell_bas = -b*np.sqrt(1-(u_ellipse**2/a**2))


plt.figure(figsize=(14,5))
plt.axhline(0, color="black", linewidth=4) #ajoute une ligne en y=0 sur tout l'axe des x pour le sol

plt.plot([0,0], [0,h1], color="black", linewidth=4) #dessine une ligne de (0,0) à (0,h1) ce qui donne le pylone P1
plt.plot([d,d], [0,h2], color="black", linewidth=4) #dessine une ligne de (d,0) à (d,h2) ce qui donne le pylone P2
plt.plot(x_tab, y_tab, color="grey", linewidth=2) #dessine la trajectoire (la partie basse de l'ellipse)

'''
Pour représenter le largage des cadeaux sur le graoh de ma trajectoire, je prends l'indice de largage j_largage,
on l'utilise dans les éq. ballistiques sur un intervalle de temps allant de 0 à t_chute [j]
'''

for n in range(len(j_largage)) :
    j = j_largage[n] #indice de largage du cadeau n
    t_chute_libre = np.linspace(0, t_chute[j], 100) #temps écoulé depuis le largage
    x_cadeau = x_0cadeau[j] + x_dot0cadeau[j] * t_chute_libre
    y_cadeau = y_0cadeau[j] + y_dot0cadeau[j] * t_chute_libre - (g * t_chute_libre**2)/2
    plt.plot(x_cadeau, y_cadeau, color=plt.cm.turbo(50+30*n), label=f"Cadeau {n+1}")
    plt.plot(x_0cadeau[j], y_0cadeau[j], "o", color=plt.cm.turbo(50+30*n))
plt.plot(x_cible, np.zeros_like(x_cible), "o", color = "red", label = "Cibles") #trace les cibles

plt.xlabel("x [m]")
plt.ylabel("y [m]")

plt.gca().set_aspect("equal", adjustable="box") #même échelle en x et en y, mais on garde les limites qu'on impose
plt.ylim(0, h1 + 0.5) #le sol (y=0) en bas du graphique, un peu de marge au-dessus du pylône P1


plt.title("Trajectoire du téléphérique si c'était un point sur l'ellipse (x en fct de y)")
plt.legend()
plt.grid(True)

plt.show()