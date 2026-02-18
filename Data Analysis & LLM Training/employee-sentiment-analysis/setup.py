from setuptools import setup, find_packages

setup(
    name='employee_sentiment_analysis',
    version='0.1.0',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    install_requires=[],
    description='Employee feedback sentiment analysis and flight-risk pipeline',
)
