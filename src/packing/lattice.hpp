#pragma once
#include "population.hpp"

// Infer primitive directions from the current geometry, then transfer strips
// across sizes. The bank stores a shortlist of distinct donor patterns.
// Cross a patch on a random power diagram between two square packings,
// aligning the donor under the 8 square symmetries and matching patch borders.
V symmetry(V x,int id){
 int n=x.size()/3;
 double a=(id%4)*pi/2;P R{cos(a),sin(a)};
 for(int i=0;i<n;i++){
    P p=pos(x,i);double t=x[3*i+2];
    if(id>=4){p.x=-p.x;t=-t;}
    p=p.rot(R);x[3*i]=p.x;x[3*i+1]=p.y;x[3*i+2]=t+a/alpha;
 }
 return x;
}
struct Cell{
 P a,b;double dy;
 V x;
 Cell(V data){
   x=data;int n=x.size()/3;double vote=0;
   for(int i=0;i<n;i++)vote+=cos(x[3*i+2]*2*alpha);
   if(vote<0)x=symmetry(x,1);
   vector<double> axs,ays,bxs,bys,ddys;
   for(int i=0;i<n;i++){
      double t=x[3*i+2]*alpha;
      if(abs(cos(t))<.76)continue;
      for(int j=0;j<n;j++){
         double delta=alpha*(x[3*j+2]-x[3*i+2]);P d=pos(x,j)-pos(x,i);
         if(cos(delta)<-.99&&abs(d.x)<.42&&d.y>.14&&d.y<.50)ddys.push_back(d.y);
         if(cos(delta)<.97)continue;
         if(abs(d.y)<.09&&d.x>.49&&d.x<.73)axs.push_back(d.x),ays.push_back(d.y);
         if(d.y>.92&&d.y<1.25&&abs(d.x)<.20)bxs.push_back(d.x),bys.push_back(d.y);
      }
   }
   auto med=[](vector<double>&arr,double back){
      if(arr.size()<3)return back;
      sort(arr.begin(),arr.end());return arr[arr.size()/2];
   };
   a={med(axs,.58),med(ays,0.)};b={med(bxs,-.028),med(bys,.619/a.x)};dy=med(ddys,.288);
 }
 V generate(int mode,int doGrow){
    V out=x;
    int ny=(mode%9<6?1:2),nx=ny*2;
    if(mode%9==1||mode%9==6)nx--;
    if(mode%9==2||mode%9==7)nx++;
    if(nx==1&&doGrow)nx=2;
    if(mode%9==8&&!doGrow)ny=0,nx=1;
    if(x.back()<3.9&&ny>1)return {};
    for(int pass=0;pass<2;pass++){
      int ix=pass; int repeat=ix?ny:nx;
      if(!repeat)continue;
      int n=out.size()/3;
      V next;
      P step=(ix?b:a)*repeat;
      if(u()<.5){if(ix)step.x=0;else step.y=0;}
      double width=(ix?step.y:step.x);
      double c=(u()-.5)*(out.back()-width-.51);
      if(u()<.28)c*=1.12;
      double rx=(u()-.5)*.12,ry=(u()-.5)*.18;
      if(u()<.44)ry=0.;
      double mid=ix?dy*.5*(u()<.65?1.:0.):(u()-.5)*.19;
      for(int i=0;i<n;i++){
         P t=pos(out,i);double ori=out[3*i+2],sign=cos(alpha*ori)>0?1:-1;
         double x0=ix?t.y+t.x*rx:t.x+t.y*ry;
         x0+=mid*sign;
         auto add=[&](P z){next.push_back(z.x);next.push_back(z.y);next.push_back(ori);};
         if(doGrow){
             if(x0>=c-.5*width)add(t+step*.5);
             if(x0< c+.5*width)add(t-step*.5);
         }else{
             if(x0>=c+.5*width)add(t-step*.5);
             if(x0< c-.5*width)add(t+step*.5);
         }
      }
      next.push_back(out.back());out.swap(next);
    }
    int n=out.size()/3;
    if(n>200||n<6||n==x.size()/3)return {};
    if(abs(e[n].loss()-x.back())>3.)return {};
    double L=e[n].loss();
    double xmin=99,xmax=-99,ymin=99,ymax=-99;
    for(int i=0;i<n;i++){
       Tree t;t.set(out[3*i],out[3*i+1],out[3*i+2]*alpha);
       xmin=min(xmin,t.xmin);xmax=max(xmax,t.xmax);ymin=min(ymin,t.ymin);ymax=max(ymax,t.ymax);
    }
    if(max(ymax-ymin,xmax-xmin)>L+.52)return {};
    for(int i=0;i<n;i++){
       out[3*i]=(out[3*i]-.5*(xmin+xmax))*(L-.48)/(xmax-xmin-.48);
       out[3*i+1]=(out[3*i+1]-.5*(ymin+ymax))*(L-.48)/(ymax-ymin-.48);
    }
    out.back()=L-.006;
    return out;
 }
};
struct Entry{double score;int source;V y;int op;};
vector<Entry> bank[201];
void trim(int n,int maxk){
 auto& a=bank[n];
 sort(a.begin(),a.end(),[](auto&b,auto&c){return b.score<c.score;});
 vector<Entry> next;
 for(auto&q:a){
   int count=0;bool reject=false;
   for(auto&r:next)if(r.source==q.source){count++;if(abs(q.score-r.score)<1.e-4*q.score)reject=true;}
   if(reject||count>maxk/3)continue;
   next.push_back(move(q));
   if(next.size()>=maxk)break;
 }
 a.swap(next);
}
