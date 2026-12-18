#include <bits/stdc++.h>
using namespace std;
constexpr int M=1902194;
signed char fold[M];
unordered_map<string,int> voc;
vector<string> words(string_view s){
 vector<string> v; v.reserve(64);
 string word;
 auto emit=[&](){ if(!word.empty()){if(word.size()>=45)word="<url>"; if(word.size()>=2&&word[0]=='\''&&word.back()=='\'')word=word.substr(1,word.size()-2);if(word.size())v.push_back(word);word.clear();}};
 for(size_t i=0;i<s.size();i++){
    unsigned char c=s[i];
    if(c=='h'&&s.substr(i,4)=="http"){emit();v.push_back("<url>");while(i+1<s.size() && s[i+1]!=' ')i++;continue;}
    if((c>='a'&&c<='z')||c==39||c>127){if(word.size()<3||c!=word.back()||c!=word[word.size()-2])word+=c;}
    else if(c>='0'&&c<='9'){emit();v.push_back("0");while(i+1<s.size()&&isdigit(s[i+1]))i++;}
    else{emit(); if(c=='?'||c=='!'||c=='*'||c=='"'||c=='.'||c==',')v.emplace_back(1,(char)c);}
 }emit();
 return v;
}
// Input always has target=-1 and group=0 in held-out partitions.
int main(){
 string s;int n=2;
 ifstream d("vocab.txt");
 while(getline(d,s)){voc[s]=n++;}
 assert(n==101862);
 ifstream f("../../r2/jigsaw/te.tsv");
 ofstream buffer("segments.bin",ios::binary),refs("ranges.bin",ios::binary),ids("segid.bin",ios::binary);
 int row=0;
 while(getline(f,s)){
    auto endid=s.find('\t');assert(endid!=string::npos);
    int id=stoi(s.substr(0,endid));ids.write((char*)&id,4);
    assert(s.substr(endid,6)=="\t-1\t0\t");s=s.substr(endid+6);
    auto v=words(s);
    if(v.empty())v.push_back("<null>");
    vector<int> all;vector<int> dots;
    int start=0;
    for(int k=0;k<(int)v.size();++k){
        auto it=voc.find(v[k]);all.push_back(it==voc.end()?1:it->second);
        bool terminal=v[k]=="."||v[k]=="!"||v[k]=="?";
        if(k-start+1>=78 || (terminal&&k-start+1>=5)){dots.push_back(k+1);start=k+1;}
    }
    if(dots.size() && all.size()-dots.back()<5)dots.pop_back();
    dots.push_back(all.size());
    for(int j=0;j<(int)dots.size();++j){
        int a=j?dots[j-1]:0, b=dots[j];
        int buf[3]={row,a,b};
        refs.write((char*)buf,sizeof(buf));
    }
    buffer.write((char*)all.data(),all.size()*4);
    row++;
 }
 assert(row==277822);
}
