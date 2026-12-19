"""Original shader expressions for the declared finite JONSWAP approximation."""
def expressions():
    inputs=['UV','Fade','Clock','ShorePower','Spacing']+[x for i in range(32) for x in (f'Wave{i}',f'WaveAmplitude{i}')]
    arrays='float4 waves[32]={'+','.join(f'Wave{i}' for i in range(32))+'};\n'
    arrays+='float4 amplitudes[32]={'+','.join(f'WaveAmplitude{i}' for i in range(32))+'};\n'
    displacement=arrays+'''float z=0;float spacing=.03125*exp2(Spacing*12.0);
[unroll]for(int i=0;i<32;++i){float4 w=waves[i];float wavelength=6.28318530718/max(length(w.xy),.000001);
float weight=saturate((wavelength-6*spacing)/(4*spacing));
z+=amplitudes[i].x*weight*sin(dot(UV,w.xy)-w.z*Clock+w.w);}
return float3(0,0,z*100*pow(saturate(Fade),ShorePower));'''
    optical=arrays+'''float2 slope=0;float unresolved=0;
[unroll]for(int i=0;i<32;++i){
 float4 w=waves[i];float phase=dot(UV,w.xy)-w.z*Clock+w.w;
 float2 footprint=float2(ddx(phase),ddy(phase));float filter=exp(-dot(footprint,footprint)/24.0);
 float2 a=amplitudes[i].x*w.xy;
 slope+=a*cos(phase)*filter;unresolved+=.5*dot(a,a)*(1-filter*filter);
}
'''
    return inputs,[(displacement,'MP_WORLD_POSITION_OFFSET'),(optical+'return normalize(float3(-slope,1));','MP_NORMAL'),
        (optical+'return pow(pow(.08,4.0)+unresolved,0.25);','MP_ROUGHNESS')]
