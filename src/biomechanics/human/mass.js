// RLU2023 masses in kg. COMs reduced onto the editor skeleton in world metres.
export const gravity=9.81
export const bodyProfile=Object.freeze({
 pelvis:11.777,trunk:26.8266,arms:7.41,foot:1.5666,shin:3.7075,patella:.0862,thigh:9.3014,
 get kg(){return this.pelvis+this.trunk+this.arms+2*(this.foot+this.shin+this.patella+this.thigh)}
})
