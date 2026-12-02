import pandas as pd
import matplotlib.pyplot as plt

# GRÁFICO 1 (TABELA DE DIFERENÇAS FINITAS)
df1 = pd.read_csv('res/imp1.csv')

plt.figure()
plt.loglog(df1['h'], df1['D+u(x)'].abs(), 'k.-', label='D+')
plt.loglog(df1['h'], df1['D0u(x)'].abs(), 'k.-', label='D0')
plt.loglog(df1['h'], df1['D3u(x)'].abs(), 'k.-', label='D3')
plt.xlabel('h')
plt.ylabel('Erro Absoluto')
plt.legend()
plt.savefig('res/imp1.png', bbox_inches='tight')
plt.close()

# GRÁFICO 2 (ESTUDO DE CONVERGÊNCIA DAS NORMAS - PVC)
df2 = pd.read_csv('res/imp2.csv')

plt.figure()
plt.loglog(df2['h'], df2['Norma_Inf'], 'k.-', label=r'$||E||_\infty$')
plt.loglog(df2['h'], df2['Norma_1'], 'b.-', label=r'$||E||_1$')
plt.loglog(df2['h'], df2['Norma_2'], 'r.-', label=r'$||E||_2$')

# Triângulo de referência de ordem 2
h_ref = df2['h'].iloc[[5, 0]].values
E_ref = df2['Norma_Inf'].iloc[5] * (h_ref / h_ref[0])**2
plt.loglog(h_ref, E_ref, 'g--', label='Referência ordem 2')

plt.xlabel('h')
plt.ylabel('Erro')
plt.legend()
plt.savefig('res/imp2.png', bbox_inches='tight')
plt.close()

# GRÁFICO 2 vs 3 (COMPARATIVO: efeito do erro no contorno)
df3 = pd.read_csv('res/imp3.csv')

plt.figure()
plt.loglog(df2['h'], df2['Norma_Inf'], 'k.-', label=r'Imp. 2 ($\alpha$ exato)')
for p, style in [(0, 'r.-'), (1, 'b.-'), (2, 'g.-')]:
    sub = df3[df3['p'] == p]
    plt.loglog(sub['h'], sub['Norma_Inf'], style, label=fr'Imp. 3 ($\alpha=h^{p}$)')
plt.xlabel('h')
plt.ylabel(r'$||E||_\infty$')
plt.legend()
plt.savefig('res/imp2_vs_imp3.png', bbox_inches='tight')
plt.close()

# GRÁFICO 4A (Neumann em x=0, ordem 1 vs ordem 2) - caso f(x) = -pi^2 sin(pi x)
df4a = pd.read_csv('res/imp4a.csv')

plt.figure()
for scheme, label, style in [(1, 'Progressiva (ordem 1)', 'r.-'),
                              (2, 'Centrada (ordem 2)', 'b.-')]:
    sub = df4a[df4a['scheme'] == scheme]
    plt.loglog(sub['h'], sub['Norma_Inf'], style, label=label)
plt.xlabel('h')
plt.ylabel(r'$||E||_\infty$')
plt.legend()
plt.savefig('res/imp4a.png', bbox_inches='tight')
plt.close()

# GRÁFICO 4B - caso f(x) = -pi^2[sin(pi x) + (1/4) cos(pi x/2)]
df4b = pd.read_csv('res/imp4b.csv')

plt.figure()
for scheme, label, style in [(1, 'Progressiva (ordem 1)', 'r.-'),
                              (2, 'Centrada (ordem 2)', 'b.-')]:
    sub = df4b[df4b['scheme'] == scheme]
    plt.loglog(sub['h'], sub['Norma_Inf'], style, label=label)
plt.xlabel('h')
plt.ylabel(r'$||E||_\infty$')
plt.legend()
plt.savefig('res/imp4b.png', bbox_inches='tight')
plt.close()


# GRAFICO 5
df5 = pd.read_csv('res/imp5.csv')

casos_info = [('imp2_imp3', 'Dirichlet-Dirichlet (Imp. 2/3)', 'k.-'),
              ('imp4a', 'Neumann prog. - Dirichlet (Imp. 4a)', 'r.-'),
              ('imp4b', 'Neumann centr. - Dirichlet (Imp. 4b)', 'b.-')]

plt.figure()
for caso, label, style in casos_info:
    sub = df5[df5['caso'] == caso]
    plt.semilogx(sub['h'], sub['Norma2_Ainv'], style, label=label)
plt.xlabel('h')
plt.ylabel(r'$||(A^h)^{-1}||_2$')
plt.legend()
plt.savefig('res/imp5_norma2.png', bbox_inches='tight')
plt.close()

plt.figure()
for caso, label, style in casos_info:
    sub = df5[df5['caso'] == caso]
    plt.semilogx(sub['h'], sub['NormaInf_Ainv'], style, label=label)
plt.xlabel('h')
plt.ylabel(r'$||(A^h)^{-1}||_\infty$')
plt.legend()
plt.savefig('res/imp5_normainf.png', bbox_inches='tight')
plt.close()


# GRÁFICO 6a vs 6b (Jacobi vs Gauss-Seidel)
df6a = pd.read_csv('res/imp6a.csv')
df6b = pd.read_csv('res/imp6b.csv')

plt.figure()
plt.loglog(df6a['h'], df6a['iteracoes'], 'ko-', label='Jacobi')
plt.loglog(df6b['h'], df6b['iteracoes'], 'rs-', label='Gauss-Seidel')
plt.xlabel('h')
plt.ylabel('Iterações até convergência')
plt.legend()
plt.savefig('res/imp6ab.png', bbox_inches='tight')
plt.close()

# GRÁFICO 6c (SOR: iterações vs omega, uma curva por h)
df6c = pd.read_csv('res/imp6c.csv')
df6c_ok = df6c[df6c['iteracoes'] > 0]  # remove os que não convergiram (-1)

plt.figure()
for M in sorted(df6c_ok['M'].unique()):
    sub = df6c_ok[df6c_ok['M'] == M].sort_values('omega')
    plt.plot(sub['omega'], sub['iteracoes'], marker='o', label=f'h=1/{M}')
plt.yscale('log')
plt.xlabel(r'$\omega$')
plt.ylabel('Iterações até convergência (log)')
plt.legend()
plt.savefig('res/imp6c.png', bbox_inches='tight')
plt.close()

# Tabela do omega ótimo por h (menor número de iterações)
melhores = df6c_ok.loc[df6c_ok.groupby('M')['iteracoes'].idxmin()]
melhores = melhores[['h', 'M', 'omega', 'iteracoes']].sort_values('M')
print(melhores)

# GRÁFICO FINAL: Jacobi vs GS vs melhor SOR por h
plt.figure()
plt.loglog(df6a['h'], df6a['iteracoes'], 'ko-', label='Jacobi')
plt.loglog(df6b['h'], df6b['iteracoes'], 'rs-', label='Gauss-Seidel ($\\omega=1$)')
plt.loglog(melhores['h'], melhores['iteracoes'], 'g^-', label='SOR (melhor $\\omega$)')
plt.xlabel('h')
plt.ylabel('Iterações até convergência')
plt.legend()
plt.savefig('res/imp6_comparativo.png', bbox_inches='tight')
plt.close()