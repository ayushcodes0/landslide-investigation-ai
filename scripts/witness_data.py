"""Content for the demonstration witness reports.

IMPORTANT — PROVENANCE
----------------------
These statements are a **demonstration dataset**. They were written for this
project in our own words, reconstructing the publicly documented facts of two
historical Hong Kong landslides (times, locations, observations and witness
categories) as reported in:

  * Morgenstern, N. & GEO (2000). "Report on the Kwun Lung Lau landslide of
    23 July 1994", GEO Report No. 103, Geotechnical Engineering Office, Hong Kong.
  * Yang, T., Mackey, S. & Cumine, E. (2008). "Final Report of the Commission of
    Inquiry into the Rainstorm Disasters 1972", GEO Report No. 229, Hong Kong.
  * Pang, H., Lo, M.K., Leung, A.Y.F. & Wu, S. (2026). "Reconstruction of
    landslide events in urban setting using LLM-based Agentic AI with multimodal
    data", Soils and Foundations 66, 101789 (open access, CC BY-NC-ND).

They are NOT verbatim transcripts of the original witness interviews, and must
not be cited as such. Witness names are fictitious placeholders. The factual
content (dates, clock times, observed phenomena) follows the public record so
that the pipeline can be demonstrated on a realistic, technically meaningful
document.
"""

KWUN_LUNG_LAU_HEADER = """GEOTECHNICAL INVESTIGATION — COMPILED WITNESS STATEMENTS
(DEMONSTRATION DATASET — SEE PROVENANCE NOTE)

Event:      Landslide below Block D, Kwun Lung Lau, Kennedy Town, Hong Kong
Date:       23 July 1994
Time:       Approximately 8:45 p.m. to 8:50 p.m.
Casualties: 5 fatalities, 3 injured
Compiled:   Post-event structured interviews with residents, caretakers and
            passers-by. 22 accounts were taken: 3 from injured residents,
            15 from nearby residents who heard or saw anomalies, and 4 from
            estate caretakers.

PROVENANCE NOTE: This document is a demonstration dataset prepared for the
Landslide Investigation AI project. The statements below were written for this
project and reconstruct publicly documented observations of the 23 July 1994
Kwun Lung Lau landslide. They are not verbatim transcripts of the original
interviews. Witness names are fictitious placeholders.
"""

# (number, name, identity, [statement paragraphs])
KWUN_LUNG_LAU_WITNESSES = [
    (
        1, "Ms A. Cheung", "local resident",
        [
            "At about 8:50 p.m. on 23 July 1994 she was walking past the front of the temporary market with her daughter, near the wire fence below the slope.",
            "She noticed some objects falling to the foot of the masonry wall. The size of the objects was about 2 to 4 inches.",
            "Moments later the wall and the slope came down. The amount of debris was very substantial and spread across the footpath.",
            "It was not raining very heavily at the time.",
        ],
    ),
    (
        2, "Mr K. Lam", "local resident",
        [
            "At about 8:00 p.m. on 23 July 1994 he was standing near the footpath below Block D.",
            "He saw black strip-like pieces falling from the face of the masonry wall, and then saw the wall itself start to move.",
            "He heard somebody shout 'Run!', and saw the wall topple down in one piece.",
        ],
    ),
    (
        3, "Ms W. Ho", "injured pedestrian",
        [
            "She was walking along the footpath below the masonry wall at the time of the collapse on 23 July 1994.",
            "She first noticed some objects falling from above.",
            "She then found the masonry wall bursting out at the mid-height. A lot of debris instantly rushed out, knocked her down and buried her.",
            "She added that after heavy rains the footpath was usually flooded by yellowish muddy water. The flooding was about knee-deep.",
        ],
    ),
    (
        4, "Ms S. Yip", "local resident",
        [
            "She was walking along the footpath shortly before the collapse on 23 July 1994. In front of her was a couple holding a baby.",
            "She did not notice anything unusual about the wall at that moment.",
        ],
    ),
    (
        5, "Mr T. Wong", "local resident",
        [
            "At about 8:50 p.m. on 23 July 1994 he heard a 'sha, sha, sha' sound, which seemed like the sound of falling sand.",
            "The sound then became louder and louder, and he noticed the masonry wall starting to collapse.",
            "The masonry wall first burst out at mid-height. The slope and the top part of the masonry wall slid down, while the lower part of the masonry wall toppled over.",
            "He also stated that several large trees on the slope had been cut down some time earlier. In his view the roots had become rotten and the soil had become loose, and he believed that cutting down the trees was the cause of the landslide.",
        ],
    ),
    (
        6, "Mr P. Chan", "local resident",
        [
            "At about 9:00 p.m. on 23 July 1994 he was on the football pitch playing football with several friends.",
            "He first saw a big tree shaking continuously near the masonry wall. He considered that the tree-shaking might have been due to objects falling from above.",
            "Seconds later there was first a loud sound like an explosion, and he saw the masonry blocks bursting out. The masonry wall and the slope then collapsed completely.",
            "He saw the rubble from the masonry wall flying in their direction.",
            "He noted that there was heavy rain prior to the failure, and that it had subsided to a light rain for some 5 to 10 minutes before the wall collapsed.",
        ],
    ),
    (
        7, "Mr L. Tsang", "local resident",
        [
            "At about 8:45 p.m. to 8:50 p.m. on 23 July 1994 he suddenly heard a loud sound. He heard only one loud sound.",
            "He looked out and saw that a landslide had occurred below Block D.",
            "He saw water running from the surface of the failed slope.",
            "It was not raining particularly heavily at the time.",
        ],
    ),
    (
        8, "Mr C. Ng", "shopkeeper",
        [
            "At about 7:50 p.m. on 23 July 1994 he walked along the footpath below the masonry wall and did not notice anything unusual.",
            "At about 8:50 p.m., while returning to his store after buying some meal boxes, he suddenly heard a loud sound.",
            "He turned and found that the masonry wall and the slope had completely collapsed. There was light rain at the time.",
        ],
    ),
    (
        9, "Mr H. Fung", "local resident",
        [
            "At about 8:40 p.m. on 23 July 1994 he heard a loud thunderous sound accompanied by a slight vibration of his flat.",
            "Looking out, he found that the masonry wall and slope below Block D of Kwun Lung Lau had collapsed.",
            "There was a pipe exposed in the landslide scar, and a lot of water was gushing out of this pipe.",
        ],
    ),
    (
        10, "Mr Y. Leung", "local resident",
        [
            "At about 7:10 p.m. to 7:15 p.m. on 23 July 1994, while on his way to his parents' home for dinner, he passed below the masonry wall.",
            "He saw yellowish muddy water seeping from the joints in the masonry wall. The seepage area was about 8 to 10 feet wide and up to a height of between 3 and 5 feet above the ground.",
            "He had seen yellowish muddy water seeping from the wall on earlier occasions during wet weather.",
            "It was raining moderately at that time.",
        ],
    ),
    (
        11, "Mr F. Kwok", "estate maintenance worker",
        [
            "He stated that in the months before July 1994 a project was carried out to increase the power supply to the estate, which involved works near the footpath.",
            "He did not observe any distress of the masonry wall during those works.",
        ],
    ),
    (
        12, "Mr D. Siu", "passer-by",
        [
            "A few days before 23 July 1994, when it was raining, he saw yellowish muddy water seeping from weepholes about 1 foot above ground level in the masonry wall.",
            "He stated that during heavy rains there had also been yellowish muddy water flooding the footpath.",
            "At about 8:30 p.m. on 23 July 1994, while walking past the wall, he noticed some yellow metallic objects and pieces of concrete falling from above. The yellow metallic objects, which were rod-like in shape, appeared to be pieces of the yellow metallic railing of the fence along the crest of the slope.",
            "Shortly after he reached home, he heard the rumbling sound of the landslide and the landslide happened shortly after he had passed the location.",
        ],
    ),
    (
        13, "Ms M. Lau", "local resident",
        [
            "She was at home on the evening of 23 July 1994 and recalled that there was light rain at the time of the collapse.",
            "She heard a loud noise from the direction of the footpath but did not see the failure itself.",
        ],
    ),
    (
        14, "Mr J. Poon", "local resident",
        [
            "Two or three days before 23 July 1994 he noticed yellowish muddy water flowing from a weephole about 8 inches above ground level in the masonry wall.",
            "At about 6:30 p.m. on 23 July 1994 he again noticed yellowish muddy water flowing from the same weephole.",
        ],
    ),
    (
        15, "Mr R. Tam", "local resident",
        [
            "At about 6:15 p.m. on 23 July 1994 he observed a hole of about 1 m diameter in the slope above the masonry wall, where the chunam surface cover had been lost.",
            "At the same time he saw yellowish muddy water flowing from several weepholes in the wall, whereas on ordinary rainy days only clear water flowed from them.",
            "There was light rain at the time of his observation.",
        ],
    ),
    (
        16, "Ms E. Chow", "local resident",
        [
            "She stated that on the afternoon of 23 July 1994 the footpath below the wall was wet and muddy, which she considered usual after prolonged rain.",
            "She did not observe any cracking of the wall.",
        ],
    ),
    (
        17, "Mr B. Cheng", "local resident",
        [
            "He recalled that during the intense rains of 22 July 1994 water was running down the slope surface above the masonry wall in several places.",
            "He did not report this to the estate office at the time.",
        ],
    ),
    (
        18, "Mr G. Ip", "estate caretaker",
        [
            "He described the large banyan trees on and above the slope, and stated that pruning of the banyan tree roots had been carried out periodically for environmental and maintenance reasons.",
            "He considered that the trees were in reasonable condition before the failure.",
        ],
    ),
    (
        19, "Mr W. Shum", "estate caretaker",
        [
            "During the period of intense rains the caretakers increased the frequency of inspection of the slope and drainage channels.",
            "On 22 July 1994 the slope was inspected at 9:00 a.m. and 2:00 p.m., and no drainage defects or blockages were reported.",
            "On 23 July 1994 further inspections were carried out at 9:20 a.m., 12:30 p.m. and 2:30 p.m., and again no defects or blockages were found in the drainage channels.",
            "At about 11:15 a.m. on 23 July 1994 he noticed seepage from a weephole at eye level in the masonry wall. He described it as clear water, with no mud and no smell.",
        ],
    ),
    (
        20, "Mr A. Yeung", "estate caretaker",
        [
            "He confirmed that the inspection records for 22 and 23 July 1994 showed no reported defects to the masonry wall.",
            "He stated that no resident had reported cracking of the wall to the estate office before the failure.",
        ],
    ),
    (
        21, "Ms N. Chu", "estate caretaker",
        [
            "She was on duty in the estate office on the evening of 23 July 1994 and heard a loud sound at about 8:50 p.m.",
            "She immediately went outside and found the footpath buried by debris, and called the emergency services.",
        ],
    ),
    (
        22, "Mr S. Kwan", "injured resident",
        [
            "He was walking home along the footpath when he heard a sound from the wall and saw material coming towards him.",
            "He was struck by debris and partly buried, and was rescued a short time later. He stated that the debris included soil, blocks of masonry and tree branches.",
        ],
    ),
]

PO_SHAN_HEADER = """COMMISSION OF INQUIRY — COMPILED WITNESS STATEMENTS
(DEMONSTRATION DATASET — SEE PROVENANCE NOTE)

Event:      Po Shan Road landslide, Mid-Levels, Hong Kong
Date:       18 June 1972
Time:       Approximately 8:50 p.m.
Context:    Failure of a large slope above Po Shan Road during an exceptional
            rainstorm; debris destroyed a residential building at Kotewall Road.

PROVENANCE NOTE: This document is a demonstration dataset prepared for the
Landslide Investigation AI project, reconstructing publicly documented
observations in our own words. It is not a verbatim transcript. Witness names
are fictitious placeholders.
"""

PO_SHAN_WITNESSES = [
    (
        1, "Mr K. Lo", "local resident",
        [
            "In the days before 18 June 1972 there had been exceptionally heavy and prolonged rainfall across Hong Kong Island.",
            "On the afternoon of 18 June 1972 he observed muddy water discharging from the slope above Po Shan Road.",
        ],
    ),
    (
        2, "Mr P. Au", "site worker",
        [
            "He stated that cracks had been noticed in the roadway and in the ground above Po Shan Road some days before the failure.",
            "The cracks appeared to widen during the heavy rain.",
        ],
    ),
    (
        3, "Mr C. Wan", "local resident",
        [
            "At about 8:50 p.m. on 18 June 1972 he heard a loud roaring sound from the direction of the slope.",
            "He saw a very large mass of soil and rock move rapidly downslope, carrying trees and parts of the retaining structures with it.",
            "The debris travelled a considerable distance and struck the buildings below.",
        ],
    ),
    (
        4, "Ms L. Tse", "local resident",
        [
            "She reported that water had been flowing across the road surface above the slope for several hours before the failure.",
            "She described the rainfall that evening as the heaviest she had experienced.",
        ],
    ),
    (
        5, "Mr H. Yuen", "local resident",
        [
            "He felt a vibration in his flat shortly before the main failure and heard a sound like continuous thunder.",
        ],
    ),
    (
        6, "Mr D. Kam", "emergency responder",
        [
            "He arrived at the site after the failure and described a very large debris deposit covering the roadway and the collapsed building.",
            "Rescue operations continued through the night.",
        ],
    ),
    (
        7, "Mr T. Sin", "local resident",
        [
            "He stated that seepage from the slope above Po Shan Road had been observed on previous occasions during heavy rain.",
        ],
    ),
    (
        8, "Ms R. Mok", "local resident",
        [
            "She was away from the area at the time and returned later to assist with the rescue operation.",
        ],
    ),
]

# A professional-engineer style reference summary, used ONLY as the reference
# text for the ROUGE / BERTScore evaluation (the paper uses the GEO Report
# summary for the same purpose). Written for this project from the public record.
KWUN_LUNG_LAU_REFERENCE_SUMMARY = """The landslide occurred at about 8:45 p.m. to 8:50 p.m. on 23 July 1994 below Block D of Kwun Lung Lau, Kennedy Town. A masonry retaining wall above a public footpath collapsed together with the slope it supported. Debris buried part of the wall and the footpath, causing five fatalities and three injuries.

In the days before the failure several witnesses observed yellowish muddy water seeping from weepholes in the masonry wall during rain, at heights of roughly 8 inches to 1 foot above ground level. Witnesses also reported that heavy rain had on previous occasions caused yellowish muddy water to flood the footpath to about knee depth.

The period of 21 to 23 July 1994 was one of intense rainfall. Estate caretakers increased the frequency of slope and drainage inspections, inspecting the slope on 22 July 1994 at 9:00 a.m. and 2:00 p.m., and on 23 July 1994 at 9:20 a.m., 12:30 p.m. and 2:30 p.m. No drainage defects or blockages were recorded. At about 11:15 a.m. on 23 July 1994 a caretaker observed clear seepage from a weephole at eye level, without mud or smell.

Warning signs escalated during the evening of 23 July 1994. At about 6:15 p.m. a resident observed a hole about 1 m in diameter in the slope where the chunam cover had been lost, together with yellowish muddy water flowing from several weepholes that normally discharged clear water. At about 6:30 p.m. muddy water was again observed from a weephole. At about 7:10 p.m. to 7:15 p.m. seepage of yellowish muddy water was observed from the joints of the masonry wall over an area some 8 to 10 feet wide and up to 3 to 5 feet above ground. At about 7:50 p.m. a shopkeeper walking along the footpath noticed nothing unusual.

Immediately before the failure, falling material was observed from the wall and the slope crest. At about 8:00 p.m. black strip-like pieces were seen falling from the wall, which then began to move. At about 8:30 p.m. a passer-by noticed yellow metallic rod-like objects, apparently from the fence railing at the slope crest, and pieces of concrete falling from above.

The failure itself occurred between about 8:40 p.m. and 9:00 p.m. Witnesses described a loud thunderous sound and slight ground vibration, a sound resembling falling sand, and an explosion-like noise accompanied by masonry blocks bursting outwards. The mechanism described consistently was that the masonry wall burst out at mid-height, the slope and the upper part of the wall slid down, and the lower part of the wall toppled over. A large tree adjacent to the wall was seen shaking continuously immediately before the collapse.

Water was prominent during and after the failure. Witnesses saw water running from the surface of the failed slope, and a pipe exposed in the landslide scar discharging a large volume of water. Rainfall had been heavy earlier in the evening and had eased to light rain some 5 to 10 minutes before the collapse.

The evidence indicates a progressive failure preceded by sustained infiltration and soil-laden seepage through the masonry wall, rather than a sudden isolated event. Confirmation of the failure mechanism requires ground investigation and stability analysis.
"""
