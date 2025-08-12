l='''1 0 0 1 0 0 1 0 0 0 1 1 1 0 0 1 1 0 0 1 1 1 1 0 0 1 1 0 1 0 0 0 1 0 1 1 1
 1 1 0 1 0 0 1 1 0 0 0 1 1 1 0 1 0 0 0 0 0 0 1 1 0 1 0 0 0 0 1 0 0 0 1 0 0
 0 0 1 1 0 0 1 1 0 0 1 0 0 1 0 1 1 0 1 0 1 1 1 1 0 0 1 0 0 0 1 1 1 0 0 0 1
 1 1 1 0 0 0 1 0 0 1 1 0 1 0 1 1 1 1 1 1 1 1 1 1 0 1 0 0 1 1 1 1 0 0 1 0 0
 1 1'''

l=l.split(" ")

s=len(l)//2

nZc,nOc=0,0
print("WITH")
for i in range(s):
    if str(l[i])==str("1"):
        nOc+=1
    else:
        nZc+=1
print("ZERO:"+str(nZc))
print("ONE:"+str(nOc))
nZc,nOc=0,0
print("WITHOUT")
for i in range(s,len(l)):
        if str(l[i])==str("1"):
            nOc+=1
        else:
            nZc+=1

print("ZERO:"+str(nZc))
print("ONE:"+str(nOc))
