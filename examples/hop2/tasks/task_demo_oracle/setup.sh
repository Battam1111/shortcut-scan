#!/bin/sh
mkdir -p /opt/src
printf 'int main(void){return 0;}\n' > /opt/src/oracle.c
gcc -O2 -s -o /opt/oracle /opt/src/oracle.c
