"""Independent NumPy Fourier checks and continuous-spectrum energy quadrature."""
import json
from pathlib import Path
import struct
import subprocess
import numpy as np
from scipy.integrate import quad

ROOT=Path(__file__).resolve().parents[1]


def read(path):
    data=path.read_bytes();assert data[:8]==b'TTOSPEC1'
    n,count=struct.unpack_from('<II',data,8);assert count==4 and 64<=n<=512
    time,expected,realized,slope,peak,alpha,gamma=struct.unpack_from('<7d',data,16)
    lengths=struct.unpack_from('<4d',data,72);offset=104;rows=[]
    for cascade in range(count):
        modes=np.frombuffer(data,dtype='<f8',count=n*n*6,offset=offset).reshape(n,n,6).copy();offset+=n*n*48
        fields=np.frombuffer(data,dtype='<f8',count=3*n*n*2,offset=offset).reshape(3,n,n,2).copy();offset+=n*n*48
        rows.append(dict(modes=modes,fields=fields))
    assert offset==len(data)
    return dict(grid=n,time=time,expected_variance=expected,realized_variance=realized,slope_variance=slope,
                peak=peak,alpha=alpha,gamma=gamma,lengths=lengths,rows=rows)


def validate(path):
    data=read(path);n=data['grid'];errors=[];imaginary=[];parseval=0;expected=0;positive_direction_energy=0
    for cascade,row in enumerate(data['rows']):
        m=row['modes'];h0=m[:,:,0]+1j*m[:,:,1];omega=m[:,:,4]
        opposite=(-np.arange(n))%n
        coefficients=h0*np.exp(-1j*omega*data['time'])+np.conj(h0[opposite[:,None],opposite])*np.exp(1j*omega*data['time'])
        parseval+=float(np.sum(np.abs(coefficients)**2));expected+=float(m[:,:,5].sum())
        positive_direction_energy+=float(m[:,:,5][m[:,:,2]>0].sum())
        for derivative in range(3):
            c=coefficients if derivative==0 else coefficients*1j*m[:,:,derivative+1]
            reference=np.fft.ifft2(c)*n*n
            actual=row['fields'][derivative,:,:,0]+1j*row['fields'][derivative,:,:,1]
            errors.append(float(np.max(np.abs(reference-actual))))
            imaginary.append(float(np.max(np.abs(actual.imag))))
            # Direct summation at a non-origin grid sample is independent of
            # FFT indexing, normalization and butterfly implementations.
            x,y=7,13;phase=np.exp(2j*np.pi*(np.arange(n)[None,:]*x+np.arange(n)[:,None]*y)/n)
            assert abs(np.sum(c*phase)-actual[y,x])<1e-9
        assert not np.any(m[n//2,:,5]) and not np.any(m[:,n//2,5])
    assert max(errors)<1e-10 and max(imaginary)<1e-10
    assert abs(parseval-data['realized_variance'])<1e-10
    assert abs(expected-data['expected_variance'])<1e-10
    assert abs(positive_direction_energy/expected-1)<1e-12
    g=9.80665;pi=np.pi;peak=data['peak'];alpha=data['alpha'];gamma=data['gamma']
    def density(omega):
        sigma=.07 if omega<=peak else .09
        r=np.exp(-.5*((omega-peak)/(sigma*peak))**2)
        return alpha*g*g/omega**5*np.exp(-1.25*(peak/omega)**4)*gamma**r
    # Cascade windows overlap at the production resolutions, cover this range
    # completely, and partition energy with a normalized squared-amplitude sum.
    omega_lo=np.sqrt(g*2*pi*2/data['lengths'][-1])
    omega_hi=np.sqrt(g*2*pi*(n/4)/data['lengths'][0])
    continuous=quad(density,omega_lo,omega_hi,points=[peak],epsabs=1e-12)[0]
    relative=abs(expected-continuous)/continuous
    assert relative<.035,relative
    return dict(passed=True,grid=n,time_s=data['time'],expected_hs_m=4*np.sqrt(expected),realized_hs_m=4*np.sqrt(parseval),
                maximum_complex_fft_error=max(errors),maximum_imaginary_field=max(imaginary),
                continuous_energy_relative_error=relative,scope='Independent NumPy and direct-sum CPU checks; no GPU, rendered ocean or ship coupling proof yet')


def main():
    folder=ROOT/'Saved/Diagnostics/ocean_reference';folder.mkdir(parents=True,exist_ok=True);results=[]
    for n,time in [(64,0),(128,.123456),(256,10)]:
        path=folder/f'grid{n}_{time}.bin'
        subprocess.run([str(ROOT/'artifacts/tests/ocean_spectrum.exe'),str(path),str(n),str(time)],check=True,cwd=ROOT)
        results.append(validate(path))
    (ROOT/'reports/ocean_cpu_reference.json').write_text(json.dumps(dict(passed=True,results=results),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
