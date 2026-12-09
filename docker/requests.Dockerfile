FROM python@sha256:2d97f6910b16bd338d3060f261f53f144965f755599aab1acda1e13cf1731b1b
RUN pip install --no-cache-dir 'pytest==8.3.5' 'iniconfig==2.1.0' 'packaging==24.2' 'pluggy==1.5.0' 'exceptiongroup==1.2.2' 'tomli==2.2.1'
