import{readFileSync as r,writeFileSync as w,mkdirSync as m}from'node:fs';
let F=new Float64Array(3400),C=new Int8Array(3400),S=new Float64Array(72);
function P(v,c,o){let n=v.length,k=c.length,K=k+1;for(let i=0;i<n;i++)S[i+1]=S[i]+v[i];F[0]=0;for(let j=1;j<=k;j++)F[j]=-1/0;for(let i=1;i<=n;i++)for(let j=0;j<=k;j++){let b=F[(i-1)*K+j],y=0;if(j){let l=c[j-1],p=i-l;if(p>=0){let u=p?F[(p-1)*K+j-1]:j<2?0:-1/0;if(u>-1/0&&(u+=S[i]-S[p])>b){b=u;y=1}}}F[i*K+j]=b;C[i*K+j]=y}o.fill(0);for(let i=n,j=k;i>0&&j>0;)if(C[i*K+j]){let l=c[j-1];for(let t=i-l;t<i;t++)o[t]=1;i-=l+1;j--}else i--;return o}
function K(g,o,s,n){let a=[],q=0;for(let i=0;i<n;i++){if(g[o+i*s])q++;else if(q){a.push(q);q=0}}if(q)a.push(q);return a}
function V(R,L,W,H,g){for(let y=0;y<H;y++)if(K(g,y*W,1,W)+''!=R[y]+'')return 0;for(let x=0;x<W;x++)if(K(g,x,W,H)+''!=L[x]+'')return 0;return 1}
function B(s){return()=>{s|=0;s=s+0x6D2B79F5|0;let t=Math.imul(s^s>>>15,1|s);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296}}
function A(R,L,W,H){
let N=W*H,M=W>H?W:H;
let z=new Float64Array(N),d=new Float64Array(N),U=new Int8Array(N),Y=new Int8Array(N),T=new Float64Array(N),w=new Float64Array(M),q=new Int8Array(M);
let bU,bV,bZ,bD=N,sol=null;
let PR=(s,o)=>{for(let y=0;y<H;y++){let b=y*W;for(let x=0;x<W;x++)w[x]=2*s[b+x]-1;P(w.subarray(0,W),R[y],q.subarray(0,W));for(let x=0;x<W;x++)o[b+x]=q[x]}};
let PC=(s,o)=>{for(let x=0;x<W;x++){for(let y=0;y<H;y++)w[y]=2*s[y*W+x]-1;P(w.subarray(0,H),L[x],q.subarray(0,H));for(let y=0;y<H;y++)o[y*W+x]=q[y]}};
for(let link=0;link<4&&!sol;link++){
let rnd=B(((link?100+link:1)*2654435761+W*131+H*17)>>>0);
if(link){for(let i=0;i<N;i++)z[i]=bZ[i]+(rnd()-.5)*.3}else z.fill(.5);
d.fill(0);bD=N;
for(let it=0;it<2500&&!sol;it++){
for(let i=0;i<N;i++)T[i]=z[i]-d[i];PR(T,U);
for(let i=0;i<N;i++)T[i]=z[i]+d[i];PC(T,Y);
let dis=0;
for(let i=0;i<N;i++){if(U[i]!=Y[i])dis++;z[i]=(U[i]+Y[i])/2;d[i]=.99*(d[i]+(U[i]-Y[i])/2)}
if(dis<bD){bD=dis;bU=U.slice();bV=Y.slice();bZ=z.slice()}
if(!dis&&V(R,L,W,H,U)){sol=U.slice();break}
if(it%100==99){let g=new Int8Array(N);for(let i=0;i<N;i++)g[i]=z[i]>=.5?1:0;if(V(R,L,W,H,g)){sol=g;break}}
}}
if(!sol){
let g=new Int8Array(N);
for(let i=0;i<N;i++)g[i]=(bZ||z)[i]>=.5?1:0;
let vC=[];for(let x=0;x<W;x++)vC[x]=K(g,x,W,H)+''!=L[x]+'';
let St=new Set();
for(let y=0;y<H;y++)if(K(g,y*W,1,W)+''!=R[y]+'')for(let x=0;x<W;x++)if(vC[x])St.add(y*W+x);
for(let i=0;i<N;i++)if(bU[i]!=bV[i])St.add(i);
let E=[...St];
if(E.length<=12){
let f=new Int8Array(N);
for(let j=0;j<(1<<E.length)&&!sol;j++){f.set(g);for(let t=0;t<E.length;t++)if(j>>t&1)f[E[t]]^=1;if(V(R,L,W,H,f))sol=f.slice()}
}
if(!sol)sol=g;
}
return sol;
}
for(let k=1;k<=10;k++){
let id='i'+String(k).padStart(3,'0');
let t=r('/input/'+id+'/puzzle.txt','utf8').trim().split('\n');
let[W,H]=t[0].split(' ').map(Number);
let R=t.slice(1,1+H).map(l=>l=='0'?[]:l.split(' ').map(Number));
let L=t.slice(1+H).map(l=>l=='0'?[]:l.split(' ').map(Number));
let s=A(R,L,W,H),o='';
for(let y=0;y<H;y++){for(let x=0;x<W;x++)o+=s[y*W+x]?'#':'.';o+='\n'}
m('/output/'+id,{recursive:true});w('/output/'+id+'/solution.txt',o);
}
