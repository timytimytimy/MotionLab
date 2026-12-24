import {gravity} from './mass.js'
import {barSize} from '../barbell.js'

// SI, right handed. These are shared model priors, not personal measurements.
export const physics=Object.freeze({
 revision:'studio-si/4',gravity,bar:barSize,friction:.5,ankle:.066,heel:-.065,toe:.185,
 padY:-.001,padHeight:.375,handWidth:.08,gripN:550,pressurePa:12000,pathScale:2.5,
 gapM:.002,palmToleranceM:.01,padToleranceM:.025,forceToleranceN:1e-5,
 supportToleranceNm:.1,plateStation:.82,shaftKg:20
})
export const lateralTrochlea=.0108 // m, anterior clearance proxy
export const longHeadRadius=.022 // m, shared effective olecranon pulley
export const elbowCapacity=Object.freeze({biceps_brachii_long:900,biceps_brachii_short:700,
 triceps_long:1100,brachialis:1200,brachioradialis:450,triceps_lateral:2300})
