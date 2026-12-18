#pragma once
// Internal coordinates use a centre 0.30 above the trunk origin. The solver
// divides angle coordinates by alpha to precondition the L-BFGS iterations.
#include<bits/stdc++.h>
using namespace std;
using V=vector<double>;
mt19937_64 rng(89914);inline double u(){return (rng()>>11)*0x1p-53;}
inline double sq(double a){return a*a;}
constexpr double pi=M_PI,alpha=2.8;
struct P{
 double x,y;
 P operator+(P b)const{return{x+b.x,y+b.y};}
 P operator-(P b)const{return{x-b.x,y-b.y};}
 P operator*(double k)const{return{x*k,y*k};}
 double dot(P b)const{return x*b.x+y*b.y;}
 double cross(P b)const{return x*b.y-y*b.x;}
 double norm2()const{return x*x+y*y;}
 P perp()const{return{-y,x};}
 P rot(P c)const{return{c.x*x-c.y*y,c.y*x+c.x*y};}
};
constexpr double top[]={.50,.2,-.05,-.30},bot[]={.2,-.05,-.30,-.50},wt[]={0,.0625,.1,.075},wb[]={.125,.20,.35,.075};
constexpr double rad[]={.196,.236,.372,.126};
P nn[4];void init(){
 for(int j=0;j<4;j++){P x={top[j]-bot[j],wb[j]-wt[j]};nn[j]=x*(1/sqrt(x.norm2()));}
}
struct Part{P p[4],normal[4],center;};
struct Tree{
 P o,axis; Part s[4];double xmin,xmax,ymin,ymax;
 void set(double x,double y,double theta){
    o={x,y};axis={cos(theta),sin(theta)};P v=axis.perp();
    xmin=x+1;xmax=x-1;ymin=y+1;ymax=y-1;
    for(int k=0;k<4;k++){
        Part& a=s[k];P t=o+v*top[k],b=o+v*bot[k];a.center=(t+b)*.5;
        a.p[0]=t+axis*wt[k];a.p[1]=b+axis*wb[k];a.p[2]=b-axis*wb[k];a.p[3]=t-axis*wt[k];
        a.normal[0]=nn[k].rot(axis);a.normal[1]=v*(-1);a.normal[2]=P{-nn[k].x,nn[k].y}.rot(axis);a.normal[3]=v;
        for(auto r:a.p){xmin=min(xmin,r.x);xmax=max(xmax,r.x);ymin=min(ymin,r.y);ymax=max(ymax,r.y);}
    }
 }
};
struct Contact{
 double depth=100;P v,z;int sign=1;
 inline bool side(const Part &a,const Part& b,int sig,double eps){
    for(int j=0;j<4;j++){
        P n=a.normal[j];double d0=n.dot(b.p[0]),d1=n.dot(b.p[1]),d2=n.dot(b.p[2]),d3=n.dot(b.p[3]);
        double dd=min(min(d0,d1),min(d2,d3));
        double d=n.dot(a.p[j])-dd+eps;
        if(d<=0)return false;
        if(d<depth){depth=d;v=n;sign=sig;z=b.p[(d0==dd)?0:(d1==dd)?1:(d2==dd)?2:3];}
    }
    return true;
 }
};

// Squared penetration penalty for the polygon parts and the bounding square.
struct Problem{
 int n,D;double eps=3e-6,force=0,L=0;Tree tree[201];double mdep=0,wall=0;
 int evals=0;
 Problem(int n):n(n),D(3*n+1){}
 double eval(const V&x,V&g){
    int k=3*n;evals++;
    double f=0,l=x[k]*.5;fill(g.begin(),g.end(),0);mdep=0;wall=0;
    for(int i=0;i<n;i++){
        int j=3*i;
        Tree &a=tree[i];a.set(x[j],x[j+1],x[j+2]*alpha);
        if(max(max(a.xmax,-a.xmin),max(a.ymax,-a.ymin))>l){
            for(int r=0;r<4;r++)for(int s=(r?0:1);s<4;s++){
                P p=a.s[r].p[s];double dx=abs(p.x)-l,dy=abs(p.y)-l;
                if(dx>0){wall=max(wall,dx);f+=dx*dx;double e=copysign(dx,p.x);g[j]+=e;g[j+2]-=e*(p.y-a.o.y)*alpha;g[k]-=.5*dx;}
                if(dy>0){wall=max(wall,dy);f+=dy*dy;double e=copysign(dy,p.y);g[j+1]+=e;g[j+2]+=e*(p.x-a.o.x)*alpha;g[k]-=.5*dy;}
            }
        }
        for(int t=0;t<i;t++){
            Tree&b=tree[t];
            if((a.o-b.o).norm2()>1.026||a.xmin>b.xmax+eps||a.xmax+eps<b.xmin||a.ymin>b.ymax+eps||a.ymax+eps<b.ymin)continue;
            int h=3*t;
            for(int r=0;r<4;r++){
               auto &p=a.s[r]; if((p.center-b.o).norm2()>sq(.507+rad[r]))continue;
               for(int q=0;q<4;q++){
                 auto &c=b.s[q]; if((p.center-c.center).norm2()>sq(rad[r]+rad[q]+.001))continue;
                 Contact J;if(!J.side(p,c,1,eps)||!J.side(c,p,-1,eps))continue;
                 mdep=max(mdep,J.depth);P z=J.v*(J.depth*J.sign);f+=J.depth*J.depth;
                 g[j]+=z.x;g[j+1]+=z.y;g[h]-=z.x;g[h+1]-=z.y;
                 g[j+2]+=(J.z-a.o).cross(z)*alpha;g[h+2]-=(J.z-b.o).cross(z)*alpha;
               }
            }
        }
    }
    if(force>0){f+=force*sq(x[k]-L);g[k]+=force*(x[k]-L);}
    else if(force<0)g[k]=0;
    return .5*f;
 }
 double extent(){double a=1e7,b=-1e7,c=a,d=b;for(int i=0;i<n;i++){auto&t=tree[i];a=min(a,t.xmin);b=max(b,t.xmax);c=min(c,t.ymin);d=max(d,t.ymax);}return max(b-a,d-c);}
 void normalize(V&x){
    V g(D);eval(x,g);double a=1e7,b=-1e7,c=a,d=b;for(int i=0;i<n;i++){auto&t=tree[i];a=min(a,t.xmin);b=max(b,t.xmax);c=min(c,t.ymin);d=max(d,t.ymax);}
    x.back()=max(b-a,d-c);for(int i=0;i<n;i++){x[3*i]-=.5*(a+b);x[3*i+1]-=.5*(c+d);}
 }
};
double dot(const V&a,const V&b){double r=0;for(int i=0;i<a.size();i++)r+=a[i]*b[i];return r;}
void axpy(V&u,double c,const V&v){for(int i=0;i<u.size();i++)u[i]+=c*v[i];}

// Limited-memory BFGS with backtracking.
struct LB{
 const static int M=10;
 int D;
 V s[M],y[M],g,q,x2,g2;
 double rho[M],a[M];
 LB(int D):D(D),g(D),q(D),x2(D),g2(D){for(int k=0;k<M;k++){s[k].resize(D);y[k].resize(D);}}
 template<class Obj> double run(Obj &pr,V& x,int iters,double target=1e-15){
    double f=pr.eval(x,g),scale=.25;int m=0;
    for(int it=0;it<iters;it++){
        if(f<target)break;
        for(int i=0;i<D;i++)q[i]=-g[i];
        for(int l=m-1;l>=max(0,m-M);l--){int j=l%M;a[j]=rho[j]*dot(q,s[j]);axpy(q,-a[j],y[j]);}
        for(double &v:q)v*=scale;
        for(int l=max(0,m-M);l<m;l++){int j=l%M;double b=rho[j]*dot(q,y[j]);axpy(q,a[j]-b,s[j]);}
        double gq=dot(g,q);if(gq>=-1.e-23)break;
        double st=1,f2;
        while(true){
            for(int i=0;i<D;i++)x2[i]=x[i]+st*q[i];
            f2=pr.eval(x2,g2);
            if(f2<=f+1e-4*st*gq)break;
            if(st<1e-8)return f;
            st*=max(.1,min(.5,-.5*st*gq/(f2-f-st*gq)));
        }
        double sy=st*(dot(g2,q)-gq);
        if(sy>1e-23){
            int j=m%M;
            for(int i=0;i<D;i++){s[j][i]=st*q[i];y[j][i]=g2[i]-g[i];}
            rho[j]=1/sy;scale=clamp(sy/dot(y[j],y[j]),.00001,1000.);m++;
        }
        swap(x,x2);swap(g,g2);
        if(f-f2<1e-10*f && f>1e-9 && it>25)break;
        f=f2;
    }
    return pr.eval(x,g);
 }
};
V readrow(int n,istream& inp){
    V a(3*n+1);for(int i=0;i<n;i++){
        int num;
        double x, y, t;
        if (!(inp >> num >> x >> y >> t) || num != n ||
            !isfinite(x) || !isfinite(y) || !isfinite(t) ||
            abs(x) > 100 || abs(y) > 100) {
            throw runtime_error("Invalid input at n=" + to_string(n));
        }
        t*=pi/180;a[i*3]=x-.30*sin(t);a[i*3+1]=y+.30*cos(t);a[i*3+2]=t/alpha;
    }
    Problem q(n);q.normalize(a);return a;
}
void writerow(const V&a,ostream&out){
 int n=a.size()/3;out<<setprecision(17);
 for(int i=0;i<n;i++){
    double t=a[i*3+2]*alpha;
    out<<n<<" "<<a[i*3]+.30*sin(t)<<" "<<a[i*3+1]-.30*cos(t)<<" "<<t*180/pi<<"\n";
 }
}
V improve(Problem&pr,const V &ini,double force=.045,int steps=220,int verbose=0){
    int n=pr.n;V x=ini;LB opt(pr.D);
    pr.force=force;pr.L=max(x.back()*.85,x.back()-.29);
    double f=opt.run(pr,x,steps);
    if(verbose)cerr<<x.back()<<":"<<f<<":"<<pr.mdep<<" ";
    for(double wt:{.001,.0}) {
        pr.force=wt;f=opt.run(pr,x,steps);
        if(verbose)cerr<<x.back()<<":"<<f<<":"<<pr.mdep<<" ";
    }
    if(pr.mdep>=pr.eps*.99){pr.force=0;f=opt.run(pr,x,3*steps);}
    if(pr.mdep>=pr.eps*.99)return ini;
    pr.normalize(x);
    return x;
}
