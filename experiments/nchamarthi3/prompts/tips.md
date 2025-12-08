#From Kaggle Writeups
Google Code Golf 2025 — Top 78 Tricks (All-Top Combined · Late Submission 963,360)
I merged the highest-scoring public solutions and distilled 78 reusable byte-saving patterns. Late Submission score: 963,360.

Benchmarks & References
Garry Moss’s compilation: 963,166 / 963,247 Link: https://www.kaggle.com/code/garrymoss/compilation-of-winning-solutions
My combined notebooks: 963,048 / 963,360
Public Google Sheet (snapshot): best 963,197
My projection from merges: 963,234 — community challenge to reach this mark is now complete.
Parallel GitHub effort collecting new bests: https://github.com/arc-code-golf/solutions
What’s Inside (short, tech)
Each trick follows: Why → Pattern → Full example (full solver snippet).
LLM extraction of the top 78 tricks from the best available solutions.
Credits to original authors are retained and linked where possible.
Credits & Acknowledgments
Huge thanks to the community—especially @garrymoss, Ches Charlemagne, @kenkrige, Juan Mellado, Vitaly Gatsko, bizy-coder, MassimilianoGhiotto, @jazivxt, and @Tony Li (myself)—for sharing code, ideas, baselines, and generous feedback that pushed the community forward, plus the many others I may have missed.

And appreciation to the top teams—especially @lukeg10081, @hellopir2, @cheeseexports, and @kayjoking—for educating the public community even during the competition period.

Note: Scores and “best” references reflect community-maintained resources and may evolve as new variants appear.

Top 78 ARC Code‑Golf Tricks
1) Instant 90° Rotation with zip(*g[::-1])
Why: Reorient rules without loops; reuse row logic on columns by rotating. Pattern: rot = [*zip(*g[::-1])] Example — Task 014 “minstatic” (ID 014):

p=lambda g:[p(zip(r,*g))or r[0]for r in[*g]if[*{*r}][2:]]
2) Recursive Grid Walker (i*0!=0 and [*map(p,...)] or ...)
Why: Branch on “is grid vs is leaf” without explicit type checks. Pattern: p=lambda i,*w:i*0!=0 and [*map(p, ...)] or <leaf> Example — Task 098 “hollowedout” (ID 098):

p=lambda i,*w:i*0!=0and[*map(p,i,i[:1]+i,i[1:]+i,*w)]or i^min(w)
3) Regex‑Driven Grid Surgery (re.sub + eval)
Why: Edit the grid’s tuple‑literal string to do neighbor/stride ops in few bytes. Pattern: eval(re.sub(PAT, REP, f"{*zip(*g),}")) Example — Task 151 “buckle” (ID 151):

import re
p=lambda g:exec('g[::-1]=eval(re.sub("0, [^0](?=[^(]*+.[^0])","4,4",f"{*zip(*g),}"));'*4)or g
4) Sliding Windows via map(zip, a,a[1:],a[2:])
Why: 1‑D neighborhoods without indices. Pattern: for *a,in map(zip,A,A[1:],A[2:]): ... Example — Task 079 “maxconway” (ID 079):

p=eval(f"lambda a:max(b:=[a {'for*a,in map(zip,a,a[1:],a[2:])'*2}if any(min(*a,*zip(*a)))],key=b.count)")
5) Transpose to Reuse Row Logic on Columns
Why: Do a row pass once, then transpose to apply it to columns. Pattern: cols = [*zip(*rows)] Example — Task 341 “bridge” (ID 341):

p=lambda g:[g:=[[g[i][j]or(9>j>=2<len({*min(g[i-1:][:3])}))*8for i in R]for j in R]for R in[range(10)]*2][1]
6) Flatten Fast with sum(g,[]) / sum(g,())
Why: Golfy flatten for counts/mode without imports. Pattern: flat = sum(g,[]) (lists) / sum(g,()) (tuples) Example — Task 247 “manymax” (ID 247):

p=lambda a,m=9:[*zip(*{(d,)*m:0for d in sum(zip(*a),())if sum(a,a).count(d)==m})]or p(a,m-1)
7) Mode via max(seq, key=seq.count)
Why: Tiny majority/color selection. Pattern: m = max(S, key=S.count) Example — Task 079 “maxconway” (ID 079):

p=eval(f"lambda a:max(b:=[a {'for*a,in map(zip,a,a[1:],a[2:])'*2}if any(min(*a,*zip(*a)))],key=b.count)")
8) Bitwise as Math (| & ^ ~ >> <<)
Why: Cheaper than branches or arithmetic. Pattern: x|y, x&y, x^y, x>>k, etc. Example — Task 252 “evenodd” (ID 252):

p=lambda g,v=0:g*0!=0and[*map(p,g,[-1,4]*9)]or-g//v&v
9) Mirror/Reverse with Slices
Why: Cheap flips, rolls, and kaleidoscopes. Pattern: g[::-1], r[:0:-1], etc. Example — Task 106 “quadruple” (ID 106):

p=lambda i,s=[],k=3:-k*i or p([*zip(*i+s)],i[::~0],k-1)
10) Byte‑State via Default Args
Why: Tiny mutable state without globals. Pattern: p=lambda g,k=K: ... Example — Task 169 “twothreefour” (ID 169):

p=lambda g,k=11,l=6:-k*g or p([(a:=1)*[a:=[c%7,a|c|(l:=l*8)][k>0<c]for c in r][::-1]for*r,in zip(*g)],k-1,0)
11) Use Booleans as Ints
Why: Branchless masks/counters (True==1). Pattern: v*(cond) or [A,B][cond] Example — Task 095 “shield” (ID 095):

p=lambda g:exec(f"g[:]={'[r.pop()or[0]<r[-1:]for r in g],'*9};"*4)or g
12) set Tricks for Uniqueness/Tests
Why: {*r} deduplicates; fast membership logic. Pattern: if[*{*r}][2:]: ... Example — Task 014 “minstatic” (ID 014):

p=lambda g:[p(zip(r,*g))or r[0]for r in[*g]if[*{*r}][2:]]
13) Walrus Operator := to Carry State
Why: Assign while evaluating to save names/bytes. Pattern: (x:=expr) Example — Task 374 “threebears” (ID 374):

p=lambda g,i=51:-i*g or p(eval(x:=f"{*zip(*g),}".replace(i//5*", 5",i//5*",7*~len({*x})%5"))[::-1],i-1)
14) Pop‑Driven Scans (r.pop() in comps)
Why: Consume streams from one side without indices. Pattern: (d:=r.pop()); ... Example — Task 230 “quadlights” (ID 230):

p=lambda g,i=6:g*(i<3)or p([[(d:=r.pop()or[0,*r][-1]*i)>>5*(d>5>4>i)for r in g]for _ in g],i-1)
15) Grid as Tuple/String: f"{*zip(*g),}"
Why: Build a compact, regex‑friendly literal for editing. Pattern: S=f"{*zip(*g),}" Example — Task 371 “farmacia” (ID 371):

p=lambda g,u=0:eval((G:=f"{*zip(*u or p(g,g)),}")[:(w:=G.rfind("1")+G.find("1")>>1)-3]+"3,"*3+G[w+5:])
16) “Do it N times” via exec("..."*N)
Why: Multiply a tiny transform instead of a loop. Pattern: exec(CODE*N) Example — Task 112 “mistletoe” (ID 112):

p=lambda g:exec("h=g[::-1]*2;g[:]=zip(*map(max,g,h[2*~[*map(max,g)].index(3):]+h));"*2)or g
17) Row+Col in One Breath via Double‑Map
Why: Compose a row pass with a transposed pass compactly. Pattern: [*map(p,g,*map(p,zip(*g),*g))] Example — Task 009 “gridlines” (ID 009):

p=lambda g,*r,i=0:[x|max({*g[i::3]}&{*g[:(i:=i+1)]})for x in r]or[*map(p,g,*map(p,zip(*g),*g))]
18) Flatten‑Counts with str(g).count(...)
Why: Global frequency counting without extra loops. Pattern: str(g).count(token) Example — Task 222 “justthebox” (ID 222):

p=lambda g:[g:=[[c*(str(r*7+g).count(2*f"{c}, ")>9)for c in r]for*r,in zip(*g)]for _ in g][5]
19) Bytes/ASCII Literals as Tiny LUTs
Why: Pack lookup tables densely. Pattern: buf= b"..."; buf[i::step] Example — Task 334 “rgbclassify” (ID 334):

p=lambda g:[[i%7,i%6,i%11]for i in b" M\x05~\x05M~MM\x05"[max(max(g))::3]]
20) Chunk‑by‑N with zip(*[iter(seq)]*N)
Why: Group a flat list into tiles with no counters. Pattern: *zip(*[iter(a)]*N), Example — Task 069 “cutandpaste” (ID 069):

def p(g):
 *b,=a=sum(g,[]);i=j=100
 while i:i-=1;a[i]==8==exec("if b[j:=j-1]%8:g+=j,;a[i-g[10]+j]=b[j];a[j]=0\n"*j)
 return*zip(*[iter(a)]*10),
21) Countdown Recursion Loop (-k*g or ...)
Why: Tiny loop without for/while. Pattern: p=lambda g,k=K:-k*g or p(F(g),k-1) Example — Task 106 “quadruple” (ID 106):

p=lambda i,s=[],k=3:-k*i or p([*zip(*i+s)],i[::~0],k-1)
22) Mirror/Unfold via Reverse‑Concat
Why: Symmetry build with slices. Pattern: j+j[::-1], [r+r[::-1] for r in g] Example — Task 194 “pinwheel2” (ID 194):

p=lambda i,s=[],k=3:-k*i or p([*zip(*i+s)],i[::~0],k-1)
23) Drop Empty Rows/Cols with filter(any, ...)
Why: Crop sprites quickly. Pattern: [*filter(any, zip(*g))] Example — Task 195 “graysprite” (ID 195):

p=lambda a,n=1:[[y&sum(a*3,())[n:=n+3]for y in x]for x in-n*a]or p([*filter(any,zip(*a))],n-1)
24) Stateful Comprehensions (Walrus Chain)
Why: Update running state in one pass. Pattern: [(x:=x OP v) ...] Example — Task 176 “hotdog” (ID 176):

p=lambda g,r=5:[[x|~r*(r:=r-x)%6for x in s]*(r:=1)for s in g]
25) Any/All as Tiny Gates
Why: Multi‑predicate control without branches. Pattern: any(r), all(cond for ...) Example — Task 046 “stitch” (ID 046):

def p(g,d=3):g=(5,),*zip(*g);return*zip(*[[sum({*x*(q+r+s)}-{5})for x in 3*r][d:3+d]for q,r,s in zip(g,g[1:],g[2:]+g)if any(r)or(d:=d-[*q,5].index(5)+s.index(5))*0]),
26) Cheap Symmetry Test (g==g[::-1])
Why: Palindrome/symmetry in bytes. Pattern: g==g[::-1] Example — Task 174 “symmetricone” (ID 174):

p=lambda g,i=1:eval(f'(g==g[::-1])*(g:=[x for x in zip(*g)if {i}in x]),'*4)[3]or p(g,i+1)
27) Sort by Equality Frequency (sorted(..., key=1 .__eq__))
Why: Rank by closeness to a constant. Pattern: sorted(seq, key=c.__eq__) Example — Task 216 “mostpixels” (ID 216):

p=lambda g:max([sorted(sum(v:=[k[i%19:i%23]for k in g[i%21:i%22]],[]),key=1 .__eq__),v]for i in range(4**9))[1]
28) Rotate‑Edit‑Rotate (Two‑Pass Columns via Rows)
Why: Reuse row logic for columns with rotation. Pattern: g=zip(*eval(EDIT)); g=...[::-1] Example — Task 198 “permeation” (ID 198):

import re;p=lambda g:exec("g[::-1]=zip(*eval(re.sub('(?=0|3, 4|3[^)]*[^)34]{6})','6^5-',str(g))));"*24)or g
29) Coordinate via Pretty‑Print Stride
Why: Use 3*W+2 stride in str(g) to locate cells. Pattern: W=3*len(g[0])+2 Example — Task 080 “gridlines2” (ID 080):

import re
def p(g):l=sum(g,[]);w=len(g);a,b,c,d=max(({*(q:=l[i:i+3]+l[i-2*~w::w*w]),0},i,q)for i in range(w*w))[2];return[g:=eval(re.sub(f"(?={-~l.index(b)*x*'.'}{a})0","y",f"{*zip(*g[::-1]),}"))for x,y in[(3,c)]*4+[(3*w+5,d)]*4][7]
30) Padding Sentinels to Avoid Bounds Checks
Why: Pad borders with a cheap frame. Pattern: [[B,*r,B] for r in g] Example — Task 238 “assimilate” (ID 238):

def p(g,s='[[8,*r,8]for r in zip(*%s)if 8in r]'):R=range(l:=len(B:=eval(s%s%g)));return[[B[i][j]*[[*{c/8:0for c in sum(g,[])if c&7}][(i>j)+(~i+l<j)*2],0<i<l-1][i in(j,~j+l)]for j in R]for i in R]
31) Self‑Bootstrap with Truthy Slice (g[N:] or p(g*2))
Why: Seed a base case without flags. Pattern: X = g[N:] or p(g*2) Example — Task 333 “greenmagnet” (ID 333):

p=lambda g:[eval("P"+9*",(P:=r.pop()or(3in r)*P)")for*r,P in zip(*g[70:]or p(g*2))]
32) Four‑Phase Machines via n//4 Index
Why: 4‑state behavior with one counter. Pattern: [f0,f1,f2,f3][n//4] Example — Task 280 “lasereyes” (ID 280):

p=lambda g,n=11:-n*g or[[P:=[((a:=(8%~P<x)*a+x%2*8|2)>2>x)*a,-6%(P-2|1-x|x),x&3][n//4]or x for x in r]for r in zip(*p(g,n-1))if[a:=0,P:=0]][::-1]
33) Reverse‑Exclude ([:0:-1]) for Fast Flip
Why: Reverse while skipping the first element. Pattern: seq[:0:-1] Example — Task 187 “linedboxes” (ID 187):

p=lambda g,i=7:g*-i or[[i:=c|2>>-i*c%7for c in[3]+r][:0:-1]for*r,in zip(*p(g,i-1))]
34) Bytes Constant as Tiny LUT/Mask
Why: Use bytes for compact patterns. Pattern: b"..."[::k] Example — Task 292 “centipede” (ID 292):

p=lambda g,v=0:g*0!=0and[*map(p,g,b'\n\x08\x08'*7)]or-g%v
35) Inline Accumulators Inside Comprehensions
Why: Replace loops with walrus‑driven scans. Pattern: i:=i-1, z:=... inside comp Example — Task 141 “bishop” (ID 141):

p=lambda g,i=1:[[*map(max,r,r[:(z:=abs(g.index(m:=max(g))+(i:=i-1)))]+m,m[z:]+r)]for r in g]
36) Integer Color Math (%, //, **)
Why: Cheap color transforms. Pattern: bit/arith mix Example — Task 220 “candyshells” (ID 220):

p=lambda g,i=3:g*-i or p([[r.pop()or[0,*r][-1]**4%84%15for r in g]for r in g],i-1)
37) Two‑Pass via Rotate‑Edit‑Back
Why: Apply row rule to columns with rotation cycles. Pattern: zip(*eval(...)); ...[::-1] Example — Task 151 “buckle” (ID 151):

import re
p=lambda g:exec('g[::-1]=eval(re.sub("0, [^0](?=[^(]*+.[^0])","4,4",f"{*zip(*g),}"));'*4)or g
38) Count Non‑zeros via sum(map(bool,r))
Why: Tiny population counts. Pattern: sum(map(bool,r)) Example — Task 105 “dottedboxes” (ID 105):

p=lambda g,i=11,k=0:-i*g or[[c*(k:=b|(1in r))or(sum(map(bool,r))-b>2>i%6)*2for c in r]for r in zip(*p(g,i-1)[::-1])if[b:=k]]
39) Compose Grids inside eval(f"...{g}...")
Why: Inline the grid string to reduce names. Pattern: eval(f"...{g}...") Example — Task 268 “fountain” (ID 268):

import re
p=lambda g,i=7:-i*g or p(eval(re.sub("0(?=%s)"%["(.%r0)*, [^0].%%r[^0], 4"%{o:=len(g)*3+4}%{o-6},r"[0, ]++(.).{,3}\).*#.*\1, \1, [0, ]+\1"][i>3],"4",f'{*zip(*g),}#{g}'))[::-1],i-1)
40) Double‑Map Variant (Different Selection)
Why: Similar to Trick #17 with alternate gating. Pattern: [*map(p,g,*map(p,zip(*g),*g))] Example — Task 356 “skyconnect” (ID 356):

p=lambda g,*r,i=0:[x|max(g[i:])&max(g[:(i:=i+1)])for x in r]or[*map(p,g,*map(p,zip(*g),*g))]
41) Cheap Mirror Tests, then Rotate
Why: Use symmetry to decide rotation. Pattern: g==g[::-1] and ... Example — Task 174 “symmetricone” (ID 174):

p=lambda g,i=1:eval(f'(g==g[::-1])*(g:=[x for x in zip(*g)if {i}in x]),'*4)[3]or p(g,i+1)
42) Delegating to sorted with Custom key
Why: Rank tiles/colors in bytes. Pattern: sorted(seq,key=...) Example — Task 216 “mostpixels” (ID 216):

p=lambda g:max([sorted(sum(v:=[k[i%19:i%23]for k in g[i%21:i%22]],[]),key=1 .__eq__),v]for i in range(4**9))[1]
43) Greedy Compose with map(max, ...)
Why: Elementwise merge by score. Pattern: [*map(max,*rows)] Example — Task 017 “cutouts” (ID 017):

p=lambda g:[[*map(max,*[r*any(-i^-j>0for i,j in zip(r,s))+s for s in g])]for*r,in zip(*g)]
44) Histogram via sum(g,g) Flatten
Why: Cheap flatten for counts. Pattern: sum(g,g) Example — Task 161 “rowandcolumn” (ID 161):

p=lambda m:[[4//(C:=sum(m,m).count)(x)*x|4//C(i)*i for i in m[0]]for x,*_ in m]
45) Backreferences on Grid String (Regex)
Why: Powerful lookarounds/refs. Pattern: re.sub(..., str(g)) Example — Task 119 “rebound” (ID 119):

import re;p=lambda i:exec('i[::-1]=zip(*eval(re.sub("0(?=.{34}[38].{34}[382])","3",str(i))));'*40)or i
46) Orientation Loops via exec("..."*N)
Why: Golf repeated passes. Pattern: exec(CYCLES*"...") Example — Task 259 “zoomnoblue” (ID 259):

p=lambda g:exec('g[:]=zip(*eval(f"{g[any(g[-1])-2::-1]}".replace(*"10"));'*24)or g
47) Bool Ordering in min/max/sorted
Why: Booleans compare as ints. Pattern: key=1 .__eq__, etc. Example — Task 216 “mostpixels” (ID 216):

p=lambda g:max([sorted(sum(v:=[k[i%19:i%23]for k in g[i%21:i%22]],[]),key=1 .__eq__),v]for i in range(4**9))[1]
48) Compose Many Tiny Wins Together
Why: Meta‑trick: rotate + regex + walrus. Pattern: mix of previous Example — Task 268 “fountain” (ID 268):

import re
p=lambda g,i=7:-i*g or p(eval(re.sub("0(?=%s)"%["(.%r0)*, [^0].%%r[^0], 4"%{o:=len(g)*3+4}%{o-6},r"[0, ]++(.).{,3}\).*#.*\1, \1, [0, ]+\1"][i>3],"4",f'{*zip(*g),}#{g}'))[::-1],i-1)
49) Byte‑String LUT (Alternative)
Why: Pack more data densely. Pattern: buf= b"..." Example — Task 334 “rgbclassify” (ID 334):

p=lambda g:[[i%7,i%6,i%11]for i in b" M\x05~\x05M~MM\x05"[max(max(g))::3]]
50) Marker‑Guided Pairing via pop + Index Tricks
Why: Select row/col matching a marker & slice it. Pattern: h:=g.pop()[~[*r,M].index(M)::-1] Example — Task 400 “cutoutoscope” (ID 400):

p=lambda g:[h[:5]for r in[*g]if(h:=g.pop()[~[*r,1].index(1)::~0])]
Tricks 51–80 (additional 30)
51) Triangle‑Wave Index with Modulo + min
Why: Generate back‑and‑forth scan indices branchlessly. Pattern: k=~‑i%(W*2-2); pos=min(k,W*2-2-k) Example — Task 357 “skybounce” (ID 357):

p=lambda g,i=10:[([8]*min(i:=~-i%(w:=(x:=len(l))*2-2),w-i)+[1]+[8]*x)[:x]for l in g]
52) Carry‑Forward With Walrus + Fallback (or)
Why: Keep “last seen” value while scanning. Pattern: P:=r.pop() or cond*P Example — Task 333 “greenmagnet” (ID 333):

p=lambda g:[eval("P"+9*",(P:=r.pop()or(3in r)*P)")for*r,P in zip(*g[70:]or p(g*2))]
53) Pick a Function by Boolean Index
Why: Branchless if/else via list index. Pattern: [f0,f1][cond](...) Example — Task 372 “blend” (ID 372):

p=lambda g,h=[]:[*map([p,max][h>[]],g,h+g[6:])]
54) Self‑Bootstrap With Truthy Slice
Why: Trigger base/seed path without flags. Pattern: g[N:] or p(g*2) Example — Task 342 “absorb” (ID 342):

p=lambda g:eval(re.sub("([1-9])((.{32})+?[^)]+?)8",r"0\2\1",f'{*zip(*g[70:]or p(g*2)),}'))[::-1]
55) Phase Switch via n//4 Table Index
Why: 4‑state machine in bytes. Pattern: [case0,case1,case2,case3][n//4] Example — Task 349 “deathstars” (ID 349):

p=lambda g,n=15:-n*g or[[P:=[max(x:=r.pop(),x%~x&P,a:=x and a+1198080|9),x or P&8**n*7and~8&P-8**n|3,x&15,x|(n-3in r)][n//4]for _ in g]for*r,in zip(*p(g,n-1))if[P:=0,a:=0]]
56) Integer‑Mask Branching via // on Counts
Why: Replace if count(...) with small arithmetic. Pattern: K//C(x)*x | K//C(y)*y Example — Task 161 “rowandcolumn” (ID 161):

p=lambda m:[[4//(C:=sum(m,m).count)(x)*x|4//C(i)*i for i in m[0]]for x,*_ in m]
57) Shift‑By‑Sum and Splice Rebuild
Why: Compute per‑column shift amount then splice. Pattern: r[:-(k:=F(r))]+k*(pad,)+r Example — Task 320 “floordivide” (ID 320):

p=lambda g:[*zip(*map(lambda*r:r[:-(k:=sum(r)//4)]+k*(8,)+r,*g))]
58) Stateful Comprehensions (Another Form)
Why: Carry a scalar across the row. Pattern: (s:=s+...) Example — Task 176 “hotdog” (ID 176):

p=lambda g,r=5:[[x|~r*(r:=r-x)%6for x in s]*(r:=1)for s in g]
59) Bool‑Chain Arithmetic for Offsets
Why: Use chained comparisons’ boolean as ints. Pattern: A!=B!=C Example — Task 343 “cityskyline” (ID 343):

p=lambda g:[(r[:8^-(r[8:12]!=r[:4]!=r[4:8])]*3)[:15]for r in g]
60) Pop‑While‑Zipping (Consume From Right)
Why: Align streams without indices. Pattern: for*x,in zip(*i): x.pop() Example — Task 352 “bluehalo” (ID 352):

p=lambda i:[i:=[[x.pop()or[0]<x[-1:]<[3]for _ in i]for*x,in zip(*i)]for _ in i][3]
61) Infer Dimension / Palette From str(i)
Why: Cheaply derive parameters from representation. Pattern: len({*str(i)})-K Example — Task 107 “enhancediag” (ID 107):

def p(i):z=len({*str(i)})-5;r=range(5*z);return[[i[x//z][y//z]or(x-z*0**i[0][1]in[u:=y-z*0**i[1][0],z*2+~u])*2for y in r]for x in r]
62) Recursive Pair‑Zip Shrink (until Winner)
Why: Reduce via windowing until base case. Pattern: [p(b) for*b,in map(zip,a,a[k:])] or base Example — Task 257 “layers2” (ID 257):

p=lambda a:[p(b)for*b,in map(zip,a,a[5:])]or max(sum(a,()),key=bool)
63) Reverse‑Exclude for Byte Savings
Why: Save a byte vs full reverse. Pattern: [:0:-1] Example — Task 187 “linedboxes” (ID 187):

p=lambda g,i=7:g*-i or[[i:=c|2>>-i*c%7for c in[3]+r][:0:-1]for*r,in zip(*p(g,i-1))]
64) Phase Switch by Integer Division in Index
Why: Pick behavior via i//K. Pattern: [case0,case1,case2][i//K] Example — Task 196 “closedloop” (ID 196):

p=lambda g,i=23:g*-i or[[q:=[c|8-c&q,c|-c&~q%3,c%4][i//8]for c in g]for g[::-1]in zip(*p(g,i-1))if(q:=8)]
65) Byte‑String LUT (RGB Triples)
Why: Denser than dicts/lists. Pattern: buf[i::step] Example — Task 334 “rgbclassify” (ID 334):

p=lambda g:[[i%7,i%6,i%11]for i in b" M\x05~\x05M~MM\x05"[max(max(g))::3]]
66) Param‑Echo Recursion (p(g,g)) to Carry State
Why: Avoid globals; carry a second copy to signal state. Pattern: [*zip(*h or p(g,g))] Example — Task 263 “theweirdone” (ID 263):

p=lambda g,h=0:-(M:=bytes(map(bool,sum(g:=[*zip(*h or p(g,g))],())))).find(M[:9],9)*g[:3]or p(g[3:]+g[:3])
67) Rotate‑and‑Replace via exec + .replace
Why: Light global edits in a loop. Pattern: str(g).replace(...); rotate Example — Task 243 “porosity” (ID 243):

p=lambda a:exec("a[::-1]=zip(*eval(str(a).replace('1, 0','1,1')));"*80)or a
68) Literal Tables via List/Index ([A,B][cond])
Why: Shorter than ternaries. Pattern: [X,Y][cond] Example — Task 120 “cremefilled” (ID 120):

p=lambda i,*w:i*0!=0and[*map(p,i,[i*2]+i,i[1:]+[i*2],*w)]or[8,i]["0"in str(w)]
69) Min/Max Over Windowed Zips
Why: Compare slices in one pass. Pattern: min([... for t in zip(...)]) Example — Task 071 “occlusion” (ID 071):

p=lambda i:min([[sum({*t}&{*max(i,key=any)})for t in zip(x,(x*2)[~n::~0])]for x in i]for n in range(16))
70) Multi‑Assign Side‑Effects in Comprehension
Why: Reuse values across expression. Pattern: m:=..., z:=... Example — Task 141 “bishop” (ID 141):

p=lambda g,i=1:[[*map(max,r,r[:(z:=abs(g.index(m:=max(g))+(i:=i-1)))]+m,m[z:]+r)]for r in g]
71) Unroll Small Repeats With String Multiplication
Why: Repeat ops byte‑cheaply. Pattern: eval('OP,'*N) / exec('...;'*N) Example — Task 321 “layers3” (ID 321):

p=lambda g:[eval('r.pop(0)or r[4]|r[9],'*4)for r in g]
72) Alias Built‑ins to Single Letters (when reused)
Why: Save bytes across repeated calls. Pattern: S=sum; ... S(i)*S(a) Example — Task 335 “hpwl2” (ID 335):

S=sum
p=lambda g,s=6:[[j^(9<9|(s:=s+S(i)*S(a))%3|S(i)>3<S(a)|~s%9)*4>>j*9for*a,j in zip(*g,i)]for i in g]
73) sorted(..., key=1 .__eq__) For “Most == 1”
Why: Frequency key from a constant. Pattern: sorted(seq,key=1 .__eq__) Example — Task 216 “mostpixels” (ID 216):

p=lambda g:max([sorted(sum(v:=[k[i%19:i%23]for k in g[i%21:i%22]],[]),key=1 .__eq__),v]for i in range(4**9))[1]
74) Triple‑Zip Morphology (Shifted Rows)
Why: Neighborhood ops with stride trims. Pattern: for q,r,s in zip(g,g[1:],g[2:]+g) Example — Task 046 “stitch” (ID 046):

def p(g,d=3):g=(5,),*zip(*g);return*zip(*[[sum({*x*(q+r+s)}-{5})for x in 3*r][d:3+d]for q,r,s in zip(g,g[1:],g[2:]+g)if any(r)or(d:=d-[*q,5].index(5)+s.index(5))*0]),
75) Consume‑Then‑Broadcast (r.pop() + Last Seen)
Why: Read tail, then decide fill. Pattern: d:=r.pop(); r[-1] or fallback(d) Example — Task 230 “quadlights” (ID 230):

p=lambda g,i=6:g*(i<3)or p([[(d:=r.pop()or[0,*r][-1]*i)>>5*(d>5>4>i)for r in g]for _ in g],i-1)
76) Zip of map(min, ...) with Rolling “Previous”
Why: One‑pass blend with previous row cache. Pattern: map(min, [i,v][cond], v:=i) Example — Task 202 “strata” (ID 202):

p=lambda g:exec("v=p,;g[:]=zip(*[map(min,[i,v][len({*v,*i,0})<3],v:=i)for*i,in g[::-1]]);"*36)or g
77) Hash (Pseudo‑Random) as a Tiny Gate
Why: Deterministic, random‑looking gate without tables. Pattern: h=hash(X); ... |= h%M < T Example — Task 363 “spritegaps” (ID 363):

from re import*
def p(g):h=hash((*g[3],));g[~h%7][3]|=h%149<1;return eval(sub(*'10',eval("'2'.join(split(sub('2',')0(',sub('[^2]','.',K:=str(g))).strip('.()'),"*3+"K))))))")))
78) Parity Using Bitwise With Default Arg
Why: Even/odd transforms without branches. Pattern: -g//v & v or g&mask Example — Task 252 “evenodd” (ID 252):

p=lambda g,v=0:g*0!=0and[*map(p,g,[-1,4]*9)]or-g//v&v
