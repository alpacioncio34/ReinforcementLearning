import csv
local = []
total_goles = 0
n_empates = 0
n_local = 0
n_visitantes = 0

with open("data.csv",mode='r') as f:
    i = -1
    for line in f:
        i = i + 1
        if i == 0:
            continue
        print(line)
        tupla = line.split(",")

        gol_local = int(tupla[1])
        gol_visitante = int(tupla[2])
        total_goles += gol_local + gol_visitante

        if gol_local == gol_visitante:
            n_empates = n_empates + 1
        elif gol_visitante > gol_local:
            n_visitantes = n_visitantes + 1
        else:
            n_local = n_local + 1

print(total_goles)
print(n_empates)
print(n_local)
print(n_visitantes)