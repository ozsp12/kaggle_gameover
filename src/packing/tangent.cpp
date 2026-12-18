#include "pack.hpp"
extern "C" int build(int n,double *x,double *y,double clearance,double radius,int*ii,int*jj,double*c,double*b,int type,double relax,int capacity){
 init();int rows=0,col=0;
 // Restrict all writes to arrays owned by NumPy.
 if (n<1 || n>200 || capacity<2) return -1;
 auto add=[&](int j,double v){if(abs(v)>1e-13){if(col>=capacity-1) throw overflow_error("matrix");ii[col]=rows;jj[col]=j;c[col]=v;col++;}};
 auto rhs=[&](double value){if(rows>=capacity) throw overflow_error("rhs"); b[rows++]=value;};
 try {
 vector<Tree>a(n),pred(n);
 for(int i=0;i<n;i++){
    Tree&t=a[i];int k=3*i;t.set(x[k],x[k+1],x[k+2]);double w=.5*x[3*n];
    if(type!=0)pred[i].set(y[k],y[k+1],y[k+2]);
    for(auto &s:t.s)for(auto p:s.p){
       if(w-abs(p.x)<4*radius){
          double sign=p.x<0?-1:1;add(k,sign);add(k+2,-sign*(p.y-t.o.y));add(3*n,-.5);rhs(w-abs(p.x));
       }
       if(w-abs(p.y)<4*radius){
          double sign=p.y<0?-1:1;add(k+1,sign);add(k+2,sign*(p.x-t.o.x));add(3*n,-.5);rhs(w-abs(p.y));
       }
    }
    for(int j=0;j<i;j++){
       const Tree &r=a[j];
       if((r.o-t.o).norm2()>sq(1.015+radius*6))continue;
       for(int h=0;h<4;h++)for(int q=0;q<4;q++){
           const auto &p=t.s[h],&s=r.s[q];
           if((p.center-s.center).norm2()>sq(rad[h]+rad[q]+6*radius))continue;
           pair<double,int> rank[8];
           for(int k=0;k<8;k++){
               auto&f=(k<4?p:s);auto&l=(k<4?s:p);P dir=f.normal[k%4];
               double support=f.p[k%4].dot(dir),gap=1e6;
               for(auto z:l.p)gap=min(gap,z.dot(dir)-support);
               rank[k]={gap,k};
           }
           int best=max_element(rank,rank+8)-rank;
           double gap0=rank[best].first;
           if(gap0>radius*5.1)continue;
           P d0=best<4?p.normal[best]:s.normal[best-4]*(-1);
           double risk=0;
           for(auto [d,k]:rank)if(k!=best&&d>gap0-relax*radius){
               P n=k<4?p.normal[k]:s.normal[k-4]*(-1);
               double cos2=d0.dot(n);
               if(cos2<.99&&gap0-d<relax*radius*sqrt(2.-2*cos2))risk=1;
           }
           if(risk&&type==0)continue;
           if(type!=0){
             auto &pt=pred[i].s[h],&st=pred[j].s[q];
             double v=-1e6;
             for(int k=0;k<8;k++){
                if(rank[k].first<gap0-5.*radius)continue;
                auto&f=(k<4?pt:st);auto&l=(k<4?st:pt);P dir=f.normal[k%4];
                double support=f.p[k%4].dot(dir),gap=1e6;
                for(auto z:l.p)gap=min(gap,z.dot(dir)-support);
                double value=gap+.18*rank[k].first;
                if(type==2)value+=.22*rank[k].first;
                if(value>v)v=value,best=k;
             }
           }
           P dir=(best<4?p:s).normal[best%4];
           int u=best<4?i:j, v=i+j-u;
           auto &p1=best<4?p:s;auto &p2=best<4?s:p;
           double support=p1.p[best%4].dot(dir);
           for(auto z:p2.p){
              double gap=z.dot(dir)-support;
              if(gap>6*radius)continue;
              add(u*3,dir.x);add(u*3+1,dir.y);add(u*3+2,(z-a[u].o).cross(dir));add(v*3,-dir.x);add(v*3+1,-dir.y);add(v*3+2,-(z-a[v].o).cross(dir));rhs(gap-clearance);
           }
       }
    }
 }
 ii[col]=rows;return col;
 } catch (const overflow_error&) { return -1; }
}
extern "C" double fix(int n,double *raw,double gap,int steps,int push){
 init();Problem p(n);p.eps=gap;V x(raw,raw+3*n+1);
 for(int j=0;j<n;j++)x[j*3+2]/=alpha;
 LB lb(p.D);V g(p.D);p.eval(x,g);
 if(push){p.force=.001;p.L=x.back()-.005;lb.run(p,x,100);}
 p.force=0;
 if(push||p.mdep>gap*.5)lb.run(p,x,steps,1.e-19);
 p.normalize(x);p.eval(x,g);
 for(int j=0;j<n;j++)x[j*3+2]*=alpha;copy(x.begin(),x.end(),raw);
 if(p.mdep>gap*.95)return 1.e6;
 return x.back();
}
