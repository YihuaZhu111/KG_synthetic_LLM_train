import random
#import openai
import json
import os
from datetime import datetime
#from openai import OpenAI



# Added code for datasets that need attention analysis.


# Sample generation configuration
examples_1_count = 20000  # Number of training samples generated using generate_example_1
repeat_times = 10 # num_template


examples_2_count = 500   # Number of evaluation samples generated using generate_example_2
qa_out_of_context_count = 300   # Number of samples generated using generate_qa_out_of_context

total_samples = (examples_1_count + examples_2_count) * repeat_times



# Three parts of names, each part has 100 completely different names, ensuring 1,000,000 unique combinations
# First Names - Common English names (100 names, completely non-repeating)
first_names = [
    "Aaron", "Adam", "Adrian", "Albert", "Alex", "Alexander", "Andrew", "Anthony", "Antonio", "Arthur",
    "Austin", "Benjamin", "Blake", "Brandon", "Brian", "Bruce", "Bryan", "Carl", "Carlos", "Charles",
    "Christian", "Christopher", "Daniel", "David", "Dennis", "Derek", "Diego", "Donald", "Douglas", "Edward",
    "Eric", "Eugene", "Frank", "Gabriel", "Gary", "George", "Gregory", "Harold", "Henry", "Jack",
    "Jacob", "James", "Jason", "Jeffrey", "Jeremy", "Jesse", "John", "Jonathan", "Jordan", "Jose",
    "Joseph", "Joshua", "Juan", "Justin", "Keith", "Kenneth", "Kevin", "Kyle", "Larry", "Lawrence",
    "Louis", "Luke", "Marcus", "Mark", "Martin", "Matthew", "Michael", "Nathan", "Nicholas", "Noah",
    "Oliver", "Oscar", "Patrick", "Paul", "Peter", "Philip", "Raymond", "Richard", "Robert", "Roger",
    "Ronald", "Ryan", "Samuel", "Scott", "Sean", "Stephen", "Steven", "Thomas", "Timothy", "Tyler",
    "Victor", "Vincent", "Walter", "Wayne", "William", "Zachary", "Abraham", "Alan", "Andre", "Angelo"
]

# Middle Names - Traditional middle names (100 names, completely non-repeating with first_names and last_names)
middle_names = [
    "Abel", "Ace", "Aden", "Aiden", "Alvin", "Amos", "Andy", "Archer", "Ari", "Ashton",
    "Atlas", "Atticus", "August", "Axel", "Beau", "Beck", "Blaine", "Bode", "Bowen", "Braden",
    "Brady", "Brant", "Brayden", "Brent", "Brett", "Brice", "Brody", "Bryce", "Cade", "Caleb",
    "Calvin", "Camden", "Cameron", "Carson", "Carter", "Case", "Cash", "Cason", "Chance", "Chase",
    "Clay", "Clayton", "Cody", "Cole", "Colin", "Colton", "Connor", "Corbin", "Corey",
    "Craig", "Cruz", "Curtis", "Dallas", "Dalton", "Dane", "Dante", "Darius", "Dean", "Declan",
    "Dexter", "Drew", "Duke", "Dylan", "Easton", "Eli", "Elijah", "Elliott", "Ellis", "Emmett",
    "Ethan", "Evan", "Felix", "Finn", "Flynn", "Ford", "Fox", "Gage", "Garrett", "Grant",
    "Grayson", "Griffin", "Gunner", "Hayes", "Heath", "Hudson", "Hugh", "Hunter", "Ian", "Ivan",
    "Jace", "Jaden", "Jax", "Jett", "Joel", "Knox", "Lane", "Leo", "Liam", "Logan", "Max", "Miles"
]

# Last Names - Common English surnames (100 names, completely non-repeating with first_names and middle_names)
last_names = [
    "Abbott", "Acosta", "Aguilar", "Allen", "Anderson", "Armstrong", "Arnold",
    "Bailey", "Baker", "Barnes", "Bell", "Bennett", "Bishop", "Black", "Blair" , "Boyd",
    "Bradley", "Brooks", "Brown", "Bryant", "Burke", "Burns", "Burton", "Butler", "Campbell", "Carpenter",
    "Carroll", "Chapman", "Clark", "Coleman", "Collins", "Cook", "Cooper", "Cox", "Crawford", "Cunningham", 
    "Curtis", "Davis", "Dawson", "Day", "Diaz", "Dixon", "Dunn",
    "Edwards", "Evans", "Ferguson", "Fernandez", "Fields", "Fisher", "Fleming", "Fletcher",
    "Flores", "Foster", "Freeman", "Fuller", "Garcia", "Gardner", "Gibson", "Gilbert",
    "Gonzalez", "Gordon", "Graham", "Gray", "Green", "Hall", "Hamilton", "Hansen",
    "Harper", "Harris", "Harrison", "Hart", "Harvey", "Hawkins", "Henderson", "Hernandez", "Hicks",
    "Hill", "Hoffman", "Holland", "Holmes", "Howard", "Hughes", "Hunt", "Jackson", "Jenkins",
    "Johnson", "Jones", "Kelly", "King", "Knight", "Lee", "Lewis", "Long", "Lopez",
    "Martinez", "Miller", "Mitchell", "Moore", "Morgan", "Morris"
]


# new name for in context learning   16*20*20 = 6400
first_names_2 = [
    "Dominic", "Easton", "Finnegan", "Gideon", "Isaiah", "Jasper",
    "Kieran", "Landon", "Maverick", "Nolan", "Oakley", "Preston", "Quinton", "Rowan", "Silas", "Tristan"
]
middle_names_2 = [
    "Apollo", "Blaze", "Caspian", "Damon", "Evander", "Falcon", "Hendrix", "Indigo", "Jericho", "Koda",
    "Leander", "Magnus", "Nico", "Onyx", "Pax", "Raven", "Sterling", "Titan", "Valor", "Zephyr"
]
last_names_2 = [
    "Blackwood", "Cross", "Donovan", "Everett", "Frost", "Graves", "Hawthorne", "Ingram", "Justice", "Kingsley",
    "Lancaster", "Montgomery", "Northwood", "Oakwood", "Quincy", "Ravencroft", "Sinclair", "Thornton", "Westbrook", "Whitmore"
]






# Extended job list (300+ jobs)
jobs = [
    # Medical and health
    "doctor", "nurse", "surgeon", "dentist", "pharmacist", "therapist", "psychologist", "psychiatrist", 
    "veterinarian", "paramedic", "radiologist", "cardiologist", "pediatrician", "dermatologist", "optometrist",
    "chiropractor", "physical therapist", "occupational therapist", "speech therapist", "nutritionist",
    
    # Education
    "teacher", "professor", "principal", "librarian", "tutor", "counselor", "coach", "trainer", 
    "researcher", "scientist", "historian", "linguist", "mathematician", "physicist", "chemist",
    "biologist", "geologist", "archaeologist", "anthropologist", "sociologist",
    
    # Technology
    "engineer", "programmer", "developer", "analyst", "architect", "designer", "technician", "consultant",
    "datascientist", "cybersecurity expert", "network administrator", "database administrator", "web developer",
    "software engineer", "hardware engineer", "systems engineer", "mechanical engineer", "electrical engineer",
    "civil engineer", "chemical engineer", "aerospace engineer", "biomedical engineer", "environmental engineer",
    
    # Business and finance
    "accountant", "banker", "financial advisor", "investment banker", "stockbroker", "insurance agent",
    "real estate agent", "sales representative", "marketing manager", "business analyst", "project manager",
    "human resources manager", "operations manager", "general manager", "ceo", "cfo", "entrepreneur",
    "economist", "auditor", "tax advisor", "financial planner",
    
    # Legal
    "lawyer", "judge", "paralegal", "legal assistant", "prosecutor", "public defender", "corporate lawyer",
    "criminal lawyer", "family lawyer", "immigration lawyer", "patent lawyer", "contract lawyer",
    
    # Arts and creative
    "artist", "musician", "singer", "actor", "dancer", "writer", "journalist", "photographer", "filmmaker",
    "graphic designer", "interior designer", "fashion designer", "animator", "illustrator", "sculptor",
    "painter", "composer", "conductor", "director", "producer", "editor", "copywriter", "blogger",
    
    # Service industry
    "chef", "waiter", "bartender", "hotel manager", "travel agent", "tour guide", "flight attendant",
    "concierge", "receptionist", "customer service representative", "retail manager", "store clerk",
    "cashier", "barber", "hairstylist", "beautician", "massage therapist", "personal trainer",
    
    # Construction and building
    "architect", "construction worker", "contractor", "electrician", "plumber", "carpenter", "painter",
    "roofer", "mason", "welder", "hvac technician", "landscaper", "surveyor", "urban planner",
    
    # Transportation
    "pilot", "flight engineer", "air traffic controller", "truck driver", "bus driver", "taxi driver",
    "delivery driver", "ship captain", "sailor", "train conductor", "mechanic", "auto technician",
    
    # Agriculture and food
    "farmer", "rancher", "agricultural scientist", "food scientist", "baker", "butcher", "fisherman",
    "food inspector", "crop specialist", "livestock manager", "forestry worker", "park ranger",
    
    # Public service
    "police officer", "firefighter", "paramedic", "social worker", "government official", "diplomat",
    "military officer", "security guard", "postal worker", "customs officer", "border patrol agent",
    "emergency dispatcher", "court clerk", "probation officer", "corrections officer",
    
    # Media and communications
    "news reporter", "news anchor", "radio host", "tv producer", "sound engineer", "camera operator",
    "video editor", "social media manager", "public relations specialist", "communications director",
    "advertising executive", "market researcher", "brand manager", "content creator", "influencer",
    
    # Sports and entertainment
    "athlete", "sports coach", "referee", "sports commentator", "fitness instructor", "yoga instructor",
    "dance instructor", "entertainment manager", "event planner", "wedding planner", "comedian",
    "magician", "circus performer", "stunt performer", "voice actor",
    
    # Retail and sales
    "sales manager", "retail buyer", "merchandise manager", "inventory manager", "warehouse manager",
    "shipping clerk", "receiving clerk", "stock clerk", "sales associate", "department manager",
    
    # Repair and maintenance services
    "repair technician", "maintenance worker", "janitor", "cleaning service worker", "pest control worker",
    "appliance repair technician", "computer repair technician", "watch repair technician", "locksmith",
    
    # Consulting and advisory
    "management consultant", "it consultant", "financial consultant", "marketing consultant", "hr consultant",
    "strategy consultant", "operations consultant", "change management consultant", "organizational consultant",
    
    # Other professional
    "translator", "interpreter", "meteorologist", "statistician", "actuary", "quality control inspector",
    "safety inspector", "environmental scientist", "marine biologist", "astronomer", "geographer",
    "cartographer", "surveyor", "appraiser", "auctioneer", "funeral director", "wedding coordinator",
    "life coach", "career counselor", "addiction counselor", "family counselor", "grief counselor"
]

# Used to track used name combinations to avoid duplicates
used_names = set()


def generate_relationship_sentence(person_a, relationship, person_b):
    """
    Generate multiple sentence patterns for person relationship sentences, randomly select one
    Multiple expressions of person_a is the relationship of person_b
    """
    templates = [
        f"{person_a} is the {relationship} of {person_b}",  # Original pattern
        f"{person_a} serves as {person_b}'s {relationship}",  # New pattern 1
        f"{person_a} acts in the role of {relationship} to {person_b}",  # New pattern 2
        f"{person_a} holds the relation of {relationship} to {person_b}"  # New pattern 3
    ]
    return random.choice(templates)

def generate_relationship_question(relationship, person):
    """
    Generate multiple sentence patterns for person relationship questions, randomly select one
    Multiple expressions of who is the relationship of person?
    """
    templates = [
        f"who is the {relationship} of {person}?",  # Original pattern
        f"who serves as {person}'s {relationship}?",  # New pattern 1
        f"who acts in the role of {relationship} to {person}?",  # New pattern 2
        f"who holds the relation of {relationship} to {person}?"  # New pattern 3
    ]
    return random.choice(templates)

def generate_relationship_question_forward(relationship, person):
    templates = [
        f"{person} is the {relationship} of who?",  # Original pattern
        f"{person} serves as whose {relationship}?",  # New pattern 1
        f"{person} acts in the role of {relationship} to who?",  # New pattern 2
        f"{person} holds the relation of {relationship} to who?"  # New pattern 3
    ]
    return random.choice(templates)

"""
{person_a} is the father of who?
{person_a} serves as whose father?
{person_a} acts in the role of father to who?
{person_a} holds the relation of father to who?
"""






def generate_job_sentence(job, person):
    """
    Generate multiple sentence patterns for job sentences, randomly select one
    Multiple expressions of job is the job of person
    """
    # Handle article
    article = "an" if job[0].lower() in "aeiou" else "a"
    
    templates = [
        f"{job} is the job of {person}",  # Original pattern
        f"{person} works as {article} {job}",  # New pattern 1
        f"{person}'s occupation is {job}",  # New pattern 2
        f"{person} is employed as {article} {job}"  # New pattern 3
    ]
    return random.choice(templates)

def generate_job_question(person):
    """
    Generate multiple sentence patterns for job questions, randomly select one
    Multiple expressions of what is the job of person?
    """
    templates = [
        f"what is the job of {person}?",  # Original pattern
        f"what does {person} work as?",  # New pattern 1
        f"what is {person}'s occupation?",  # New pattern 2
        f"what is {person} employed as?"  # New pattern 3
    ]
    return random.choice(templates)

def generate_job_question_forward(person):
    """
    Generate multiple sentence patterns for job questions in forward format, randomly select one
    Expressions with question word at the end
    """
    templates = [
        f"{person}'s job is what?",  # Original pattern forward
        f"{person} works as what?",  # New pattern 1 forward
        f"{person}'s occupation is what?",  # New pattern 2 forward
        f"{person} is employed as what?"  # New pattern 3 forward
    ]
    return random.choice(templates)

def generate_complex_job_sentence(job, relationship, person):
    """
    Generate multiple sentence patterns for complex job sentences, randomly select one
    Multiple expressions of job is the job of the relationship of person
    """
    # Handle article
    article = "an" if job[0].lower() in "aeiou" else "a"
    
    templates = [
        f"{job} is the job of the {relationship} of {person}",  # Original pattern
        f"the {relationship} of {person} works as {article} {job}",  # New pattern 1
        f"the {relationship} of {person}'s occupation is {job}",  # New pattern 2
        f"the {relationship} of {person} is employed as {article} {job}"  # New pattern 3
    ]
    return random.choice(templates)

def generate_complex_job_question(relationship, person):
    """
    Generate multiple sentence patterns for complex job questions, randomly select one
    Multiple expressions of what is the job of the relationship of person?
    """
    templates = [
        f"what is the job of the {relationship} of {person}?",  # Original pattern
        f"what does the {relationship} of {person} work as?",  # New pattern 1
        f"what is the {relationship} of {person}'s occupation?",  # New pattern 2
        f"what is the {relationship} of {person} employed as?"  # New pattern 3
    ]
    return random.choice(templates)


def generate_full_name():
    """Generate a complete three-part name"""
    while True:
        first = random.choice(first_names)
        middle = random.choice(middle_names)
        last = random.choice(last_names)
        full_name = f"{first} {middle} {last}"
        
        # If this name combination hasn't been used, use it
        if full_name not in used_names:
            used_names.add(full_name)
            return full_name
        
        # If all possible combinations are exhausted, reset the set
        max_combinations = len(first_names) * len(middle_names) * len(last_names)
        if len(used_names) >= max_combinations:
            used_names.clear()
            used_names.add(full_name)
            return full_name

used_names_2 = set()

def generate_full_name_2():
    """Generate a complete three-part name"""
    while True:
        first = random.choice(first_names_2)
        middle = random.choice(middle_names_2)
        last = random.choice(last_names_2)
        full_name = f"{first} {middle} {last}"
        
        if full_name not in used_names_2:
            used_names_2.add(full_name)
            return full_name
        
        max_combinations = len(first_names_2) * len(middle_names_2) * len(last_names_2)
        if len(used_names_2) >= max_combinations:
            used_names_2.clear()
            used_names_2.add(full_name)
            return full_name

def generate_example_1(repeat_times=1):
    """Generate multiple versions using the same names and jobs but different sentence patterns"""
    # Generate three different complete names
    chosen_names = [generate_full_name() for _ in range(3)]
    # Randomly select three different jobs from the job list
    chosen_jobs = random.sample(jobs, 3)

    n1, n2, n3 = chosen_names
    j1, j2, j3 = chosen_jobs
    
    # Store all generated contexts and QA pairs
    all_contexts = []
    
    # —— Randomly select relationship types once (consistent across all versions) —— #
    idx1 = random.randrange(3)     # Corresponds to context_1_x
    idx2 = random.randrange(3)     # Corresponds to context_2_x
    
    # Define relationship type mapping
    relationship_1_options = ["father", "uncle", "wife"]
    relationship_2_options = ["brother", "friend", "spouse"]
    relationship_4_options = ["son", "niece", "husband"] 
    relationship_5_options = ["brother", "friend", "spouse"]
    relationship_6_options = ["father", "uncle", "wife"]
    
    # Determine the relationship types to use based on selection
    selected_rel_1 = relationship_1_options[idx1]
    selected_rel_2 = relationship_2_options[idx2]
    selected_rel_4 = relationship_4_options[idx1]  # Follows group 1
    selected_rel_5 = relationship_5_options[idx2]  # Follows group 2
    selected_rel_6 = relationship_6_options[idx1]  # Follows group 1
    
    # Generate multiple versions with different sentence patterns for the same name and job combination
    for repeat in range(repeat_times):
        # Group 1: Use selected relationship type, but randomly select sentence template
        c1 = generate_relationship_sentence(n2, selected_rel_1, n1)

        # Group 2: Use selected relationship type, but randomly select sentence template
        c2 = generate_relationship_sentence(n3, selected_rel_2, n2)

        # Group 3: Fixed (jobs) - use new sentence templates
        job_sentences = [
            generate_job_sentence(j1, n1),
            generate_job_sentence(j2, n2),
            generate_job_sentence(j3, n3)
        ]
        c3 = ". ".join(job_sentences)

        # Group 4: Corresponds to group 1 relationship, use selected relationship type
        c4 = generate_relationship_sentence(n1, selected_rel_4, n2)

        # Group 5: Corresponds to group 2 relationship, use selected relationship type
        c5 = generate_relationship_sentence(n2, selected_rel_5, n3)

        # Group 6: Corresponds to group 1 relationship, use selected relationship type
        c6 = generate_complex_job_sentence(j2, selected_rel_6, n1)

        # Put 6 sentences into a list and randomly shuffle the order
        contexts = [c1, c2, c3, c4, c5, c6]
        random.shuffle(contexts)
        
        # Generate context for current version
        final_context = ". ".join(contexts) + "."
        all_contexts.append(final_context.strip())
    
    qa_pairs = []
        # Function to generate QA pairs
    def generate_qa_pairs_for_version(idx1, idx2, n1, n2, n3, j1, j2, j3):
        qa_list = []
        
        # Generate corresponding QA pairs based on idx1 and idx2 combination
        if idx1 == 0:  # context_1_1: n2 is the father of n1
            if idx2 == 0:  # context_2_1: n3 is the brother of n2
                qa_list.extend([
                    f"{generate_relationship_question('father', n1)} {n2}",
                    f"{generate_relationship_question('son', n2)} {n1}",
                    f"{generate_relationship_question('brother', n2)} {n3}",
                    f"{generate_relationship_question('brother', n3)} {n2}",
                    f"{generate_relationship_question_forward('father', n2)} {n1}",
                    f"{generate_relationship_question_forward('son', n1)} {n2}",
                    f"{generate_relationship_question_forward('brother', n3)} {n2}",
                    f"{generate_relationship_question_forward('brother', n2)} {n3}",
                    f"{generate_job_question(n1)} {j1}",
                    f"{generate_job_question(n2)} {j2}",
                    f"{generate_job_question(n3)} {j3}",
                    f"{generate_job_question_forward(n1)} {j1}",
                    f"{generate_job_question_forward(n2)} {j2}",
                    f"{generate_job_question_forward(n3)} {j3}",
                    f"{generate_complex_job_question('father', n1)} {j2}"
                ])
            elif idx2 == 1:  # context_2_2: n3 is the friend of n2
                qa_list.extend([
                    f"{generate_relationship_question('father', n1)} {n2}",
                    f"{generate_relationship_question('son', n2)} {n1}",
                    f"{generate_relationship_question('friend', n2)} {n3}",
                    f"{generate_relationship_question('friend', n3)} {n2}",
                    f"{generate_relationship_question_forward('father', n2)} {n1}",
                    f"{generate_relationship_question_forward('son', n1)} {n2}",
                    f"{generate_relationship_question_forward('friend', n3)} {n2}",
                    f"{generate_relationship_question_forward('friend', n2)} {n3}",
                    f"{generate_job_question(n1)} {j1}",
                    f"{generate_job_question(n2)} {j2}",
                    f"{generate_job_question(n3)} {j3}",
                    f"{generate_job_question_forward(n1)} {j1}",
                    f"{generate_job_question_forward(n2)} {j2}",
                    f"{generate_job_question_forward(n3)} {j3}",
                    f"{generate_complex_job_question('father', n1)} {j2}"
                ])
            elif idx2 == 2:  # context_2_3: n3 is the spouse of n2
                qa_list.extend([
                    f"{generate_relationship_question('father', n1)} {n2}",
                    f"{generate_relationship_question('son', n2)} {n1}",
                    f"{generate_relationship_question('spouse', n2)} {n3}",
                    f"{generate_relationship_question('spouse', n3)} {n2}",
                    f"{generate_relationship_question_forward('father', n2)} {n1}",
                    f"{generate_relationship_question_forward('son', n1)} {n2}",
                    f"{generate_relationship_question_forward('spouse', n3)} {n2}",
                    f"{generate_relationship_question_forward('spouse', n2)} {n3}",
                    f"{generate_job_question(n1)} {j1}",
                    f"{generate_job_question(n2)} {j2}",
                    f"{generate_job_question(n3)} {j3}",
                    f"{generate_job_question_forward(n1)} {j1}",
                    f"{generate_job_question_forward(n2)} {j2}",
                    f"{generate_job_question_forward(n3)} {j3}",
                    f"{generate_complex_job_question('father', n1)} {j2}"
                ])
                
        elif idx1 == 1:  # context_1_2: n2 is the uncle of n1
            if idx2 == 0:  # context_2_1: n3 is the brother of n2
                qa_list.extend([
                    f"{generate_relationship_question('uncle', n1)} {n2}",
                    f"{generate_relationship_question('niece', n2)} {n1}",
                    f"{generate_relationship_question('brother', n2)} {n3}",
                    f"{generate_relationship_question('brother', n3)} {n2}",
                    f"{generate_relationship_question_forward('uncle', n2)} {n1}",
                    f"{generate_relationship_question_forward('niece', n1)} {n2}",
                    f"{generate_relationship_question_forward('brother', n3)} {n2}",
                    f"{generate_relationship_question_forward('brother', n2)} {n3}",
                    f"{generate_job_question(n1)} {j1}",
                    f"{generate_job_question(n2)} {j2}",
                    f"{generate_job_question(n3)} {j3}",
                    f"{generate_job_question_forward(n1)} {j1}",
                    f"{generate_job_question_forward(n2)} {j2}",
                    f"{generate_job_question_forward(n3)} {j3}",
                    f"{generate_complex_job_question('uncle', n1)} {j2}"
                ])
            elif idx2 == 1:  # context_2_2: n3 is the friend of n2
                qa_list.extend([
                    f"{generate_relationship_question('uncle', n1)} {n2}",
                    f"{generate_relationship_question('niece', n2)} {n1}",
                    f"{generate_relationship_question('friend', n2)} {n3}",
                    f"{generate_relationship_question('friend', n3)} {n2}",
                    f"{generate_relationship_question_forward('uncle', n2)} {n1}",
                    f"{generate_relationship_question_forward('niece', n1)} {n2}",
                    f"{generate_relationship_question_forward('friend', n3)} {n2}",
                    f"{generate_relationship_question_forward('friend', n2)} {n3}",
                    f"{generate_job_question(n1)} {j1}",
                    f"{generate_job_question(n2)} {j2}",
                    f"{generate_job_question(n3)} {j3}",
                    f"{generate_job_question_forward(n1)} {j1}",
                    f"{generate_job_question_forward(n2)} {j2}",
                    f"{generate_job_question_forward(n3)} {j3}",
                    f"{generate_complex_job_question('uncle', n1)} {j2}"
                ])
            elif idx2 == 2:  # context_2_3: n3 is the spouse of n2
                qa_list.extend([
                    f"{generate_relationship_question('uncle', n1)} {n2}",
                    f"{generate_relationship_question('niece', n2)} {n1}",
                    f"{generate_relationship_question('spouse', n2)} {n3}",
                    f"{generate_relationship_question('spouse', n3)} {n2}",
                    f"{generate_relationship_question_forward('uncle', n2)} {n1}",
                    f"{generate_relationship_question_forward('niece', n1)} {n2}",
                    f"{generate_relationship_question_forward('spouse', n3)} {n2}",
                    f"{generate_relationship_question_forward('spouse', n2)} {n3}",
                    f"{generate_job_question(n1)} {j1}",
                    f"{generate_job_question(n2)} {j2}",
                    f"{generate_job_question(n3)} {j3}",
                    f"{generate_job_question_forward(n1)} {j1}",
                    f"{generate_job_question_forward(n2)} {j2}",
                    f"{generate_job_question_forward(n3)} {j3}",
                    f"{generate_complex_job_question('uncle', n1)} {j2}"
                ])
                
        elif idx1 == 2:  # context_1_3: n2 is the wife of n1
            if idx2 == 0:  # context_2_1: n3 is the brother of n2
                qa_list.extend([
                    f"{generate_relationship_question('wife', n1)} {n2}",
                    f"{generate_relationship_question('husband', n2)} {n1}",
                    f"{generate_relationship_question('brother', n2)} {n3}",
                    f"{generate_relationship_question('brother', n3)} {n2}",
                    f"{generate_relationship_question_forward('wife', n2)} {n1}",
                    f"{generate_relationship_question_forward('husband', n1)} {n2}",
                    f"{generate_relationship_question_forward('brother', n3)} {n2}",
                    f"{generate_relationship_question_forward('brother', n2)} {n3}",
                    f"{generate_job_question(n1)} {j1}",
                    f"{generate_job_question(n2)} {j2}",
                    f"{generate_job_question(n3)} {j3}",
                    f"{generate_job_question_forward(n1)} {j1}",
                    f"{generate_job_question_forward(n2)} {j2}",
                    f"{generate_job_question_forward(n3)} {j3}",
                    f"{generate_complex_job_question('wife', n1)} {j2}"
                ])
            elif idx2 == 1:  # context_2_2: n3 is the friend of n2
                qa_list.extend([
                    f"{generate_relationship_question('wife', n1)} {n2}",
                    f"{generate_relationship_question('husband', n2)} {n1}",
                    f"{generate_relationship_question('friend', n2)} {n3}",
                    f"{generate_relationship_question('friend', n3)} {n2}",
                    f"{generate_relationship_question_forward('wife', n2)} {n1}",
                    f"{generate_relationship_question_forward('husband', n1)} {n2}",
                    f"{generate_relationship_question_forward('friend', n3)} {n2}",
                    f"{generate_relationship_question_forward('friend', n2)} {n3}",
                    f"{generate_job_question(n1)} {j1}",
                    f"{generate_job_question(n2)} {j2}",
                    f"{generate_job_question(n3)} {j3}",
                    f"{generate_job_question_forward(n1)} {j1}",
                    f"{generate_job_question_forward(n2)} {j2}",
                    f"{generate_job_question_forward(n3)} {j3}",
                    f"{generate_complex_job_question('wife', n1)} {j2}"
                ])
            elif idx2 == 2:  # context_2_3: n3 is the spouse of n2
                qa_list.extend([
                    f"{generate_relationship_question('wife', n1)} {n2}",
                    f"{generate_relationship_question('husband', n2)} {n1}",
                    f"{generate_relationship_question('spouse', n2)} {n3}",
                    f"{generate_relationship_question('spouse', n3)} {n2}",
                    f"{generate_relationship_question_forward('wife', n2)} {n1}",
                    f"{generate_relationship_question_forward('husband', n1)} {n2}",
                    f"{generate_relationship_question_forward('spouse', n3)} {n2}",
                    f"{generate_relationship_question_forward('spouse', n2)} {n3}",
                    f"{generate_job_question(n1)} {j1}",
                    f"{generate_job_question(n2)} {j2}",
                    f"{generate_job_question(n3)} {j3}",
                    f"{generate_job_question_forward(n1)} {j1}",
                    f"{generate_job_question_forward(n2)} {j2}",
                    f"{generate_job_question_forward(n3)} {j3}",
                    f"{generate_complex_job_question('wife', n1)} {j2}"
                ])
        
        return qa_list
        
        # Generate QA pairs for current version
    qa_pairs = generate_qa_pairs_for_version(idx1, idx2, n1, n2, n3, j1, j2, j3)
        
        # Shuffle the order of QA pairs
    random.shuffle(qa_pairs)
 
    
    # Return contexts and QA pairs for all versions
    return all_contexts, qa_pairs

def generate_example_2(repeat_times=1):
    """Generate multiple versions using the same names and jobs but different sentence patterns"""
    # Generate three different complete names
    chosen_names = [generate_full_name() for _ in range(3)]
    # Randomly select three different jobs from the job list
    chosen_jobs = random.sample(jobs, 3)

    n1, n2, n3 = chosen_names
    j1, j2, j3 = chosen_jobs
    
    # Store all generated contexts and QA pairs
    all_contexts = []


    # —— Randomly select relationship types once (consistent across all versions) —— #
    idx1 = random.randrange(3)     # Corresponds to context_1_x
    idx2 = random.randrange(3)     # Corresponds to context_2_x
    use_c1_instead_of_c4 = random.choice([True, False])  # Decide whether to use c1 or c4
    
    # Define relationship type mapping
    relationship_1_options = ["father", "uncle", "wife"]
    relationship_2_options = ["brother", "friend", "spouse"]
    relationship_4_options = ["son", "niece", "husband"] 
    relationship_5_options = ["brother", "friend", "spouse"]
    relationship_6_options = ["father", "uncle", "wife"]
    
    # Determine the relationship types to use based on selection
    selected_rel_1 = relationship_1_options[idx1]
    selected_rel_2 = relationship_2_options[idx2]
    selected_rel_4 = relationship_4_options[idx1]  # Follows group 1
    selected_rel_5 = relationship_5_options[idx2]  # Follows group 2
    selected_rel_6 = relationship_6_options[idx1]  # Follows group 1
    
    # Generate multiple versions with different sentence patterns for the same name and job combination
    for repeat in range(repeat_times):
        # Group 1: Use selected relationship type, but randomly select sentence template
        c1 = generate_relationship_sentence(n2, selected_rel_1, n1)

        # Group 2: Use selected relationship type, but randomly select sentence template
        c2 = generate_relationship_sentence(n3, selected_rel_2, n2)

        # Group 3: Fixed (jobs) - use new sentence templates
        job_sentences = [
            generate_job_sentence(j1, n1),
            generate_job_sentence(j2, n2),
            generate_job_sentence(j3, n3)
        ]
        c3 = ". ".join(job_sentences)

        # Group 4: Corresponds to group 1 relationship, use selected relationship type
        c4 = generate_relationship_sentence(n1, selected_rel_4, n2)
        # person_a is the relationship of person_b

        # Group 5: Corresponds to group 2 relationship, use selected relationship type
        c5 = generate_relationship_sentence(n2, selected_rel_5, n3)

        # Select c1 or c4 based on predetermined choice
        selected_c1_or_c4 = c1 if use_c1_instead_of_c4 else c4
        
        # Combine selected context and fixed c3
        contexts = [selected_c1_or_c4, c2, c3]
        random.shuffle(contexts)
        
        # Generate context for current version
        final_context = ". ".join(contexts) + "."
        all_contexts.append(final_context.strip())

    qa_list_completion = []
    qa_list_completion_people = []
    qa_list_completion_people_froward = []
    qa_list_completion_job = []
    qa_list_completion_job_forward = []
    qa_list_completion_complex_job = []
    qa_list_inversion = []
    qa_list_inversion_forward = []
    qa_list_symmetry = []
    qa_list_symmetry_forward = []
    def generate_qa_pairs(idx1, idx2, n1, n2, n3, j1, j2, j3):
        
        # Generate corresponding QA pairs based on idx1 and idx2 combination
        if idx1 == 0:  # context_1_1: n2 is the father of n1
            if idx2 == 0:  # context_2_1: n3 is the brother of n2
                if selected_c1_or_c4 == c1:
                    qa_list_completion.extend([
                        f"{generate_relationship_question('father', n1)}\n{n2}",
                        # who is the {relationship} of {person}?
                        f"{generate_relationship_question('brother', n2)}\n{n3}",
                        f"{generate_relationship_question_forward('father', n2)}\n{n1}",
                        f"{generate_relationship_question_forward('brother', n3)}\n{n2}",
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                        f"{generate_complex_job_question('father', n1)}\n{j2}",
                    ])
                    qa_list_completion_people.extend([
                        f"{generate_relationship_question('father', n1)}\n{n2}",
                        f"{generate_relationship_question('brother', n2)}\n{n3}",
                    ])
                    qa_list_completion_people_froward.extend([
                        f"{generate_relationship_question_forward('father', n2)}\n{n1}",
                        f"{generate_relationship_question_forward('brother', n3)}\n{n2}",
                    ])
                    qa_list_completion_job.extend([
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                    ])
                    qa_list_completion_job_forward.extend([
                        f"{generate_job_question_forward(n1)}\n{j1}",
                        f"{generate_job_question_forward(n2)}\n{j2}",
                        f"{generate_job_question_forward(n3)}\n{j3}",
                    ])
                    qa_list_completion_complex_job.extend([
                        f"{generate_complex_job_question('father', n1)}\n{j2}",
                    ])
                    qa_list_inversion.extend([
                        f"{generate_relationship_question('son', n2)}\n{n1}",
                    ]) # who is the son of n2? n1
                    
                    qa_list_symmetry.extend([
                        f"{generate_relationship_question('brother', n3)}\n{n2}",
                    ]) #  n3 is the brother of n2, who is the brother of n3? n2

                    qa_list_inversion_forward.extend([
                        f"{generate_relationship_question_forward('son', n1)}\n{n2}",
                    ])
                    qa_list_symmetry_forward.extend([
                        f"{generate_relationship_question_forward('brother', n2)}\n{n3}",
                    ]) 

                elif selected_c1_or_c4 == c4:
                    qa_list_completion.extend([
                        f"{generate_relationship_question('son', n2)}\n{n1}",
                        f"{generate_relationship_question('brother', n2)}\n{n3}",
                        f"{generate_relationship_question_forward('son', n1)}\n{n2}",
                        f"{generate_relationship_question_forward('brother', n3)}\n{n2}",
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                        f"{generate_complex_job_question('son', n2)}\n{j1}",
                    ])
                    qa_list_completion_people.extend([
                        f"{generate_relationship_question('son', n2)}\n{n1}",
                        f"{generate_relationship_question('brother', n2)}\n{n3}",
                    ])
                    qa_list_completion_people_froward.extend([
                        f"{generate_relationship_question_forward('son', n1)}\n{n2}",
                        f"{generate_relationship_question_forward('brother', n3)}\n{n2}",
                    ])
                    qa_list_completion_job.extend([
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                    ])
                    qa_list_completion_job_forward.extend([
                        f"{generate_job_question_forward(n1)}\n{j1}",
                        f"{generate_job_question_forward(n2)}\n{j2}",
                        f"{generate_job_question_forward(n3)}\n{j3}",
                    ])
                    qa_list_completion_complex_job.extend([
                        f"{generate_complex_job_question('son', n2)}\n{j1}",
                    ])
                    qa_list_inversion.extend([
                        f"{generate_relationship_question('father', n1)}\n{n2}",
                    ])
                    qa_list_symmetry.extend([
                        f"{generate_relationship_question('brother', n3)}\n{n2}",
                    ])
                    qa_list_inversion_forward.extend([
                        f"{generate_relationship_question_forward('father', n2)}\n{n1}",
                    ])
                    qa_list_symmetry_forward.extend([
                        f"{generate_relationship_question_forward('brother', n2)}\n{n3}",
                    ]) 
            elif idx2 == 1:  # context_2_2: n3 is the friend of n2
                if selected_c1_or_c4 == c1:
                    qa_list_completion.extend([
                        f"{generate_relationship_question('father', n1)}\n{n2}",
                        f"{generate_relationship_question('friend', n2)}\n{n3}",
                        f"{generate_relationship_question_forward('father', n2)}\n{n1}",
                        f"{generate_relationship_question_forward('friend', n3)}\n{n2}",
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                        f"{generate_complex_job_question('father', n1)}\n{j2}",
                    ])
                    qa_list_completion_people.extend([
                        f"{generate_relationship_question('father', n1)}\n{n2}",
                        f"{generate_relationship_question('friend', n2)}\n{n3}",
                    ])
                    qa_list_completion_people_froward.extend([
                        f"{generate_relationship_question_forward('father', n2)}\n{n1}",
                        f"{generate_relationship_question_forward('friend', n3)}\n{n2}",
                    ])
                    qa_list_completion_job.extend([
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                    ])
                    qa_list_completion_job_forward.extend([
                        f"{generate_job_question_forward(n1)}\n{j1}",
                        f"{generate_job_question_forward(n2)}\n{j2}",
                        f"{generate_job_question_forward(n3)}\n{j3}",
                    ])
                    qa_list_completion_complex_job.extend([
                        f"{generate_complex_job_question('father', n1)}\n{j2}",
                    ])
                    qa_list_inversion.extend([
                        f"{generate_relationship_question('son', n2)}\n{n1}",
                    ])
                    qa_list_symmetry.extend([
                        f"{generate_relationship_question('friend', n3)}\n{n2}",
                    ])
                    qa_list_inversion_forward.extend([
                        f"{generate_relationship_question_forward('son', n1)}\n{n2}",
                    ])
                    qa_list_symmetry_forward.extend([
                        f"{generate_relationship_question_forward('friend', n2)}\n{n3}",
                    ]) 
                elif selected_c1_or_c4 == c4:
                    qa_list_completion.extend([
                        f"{generate_relationship_question('son', n2)}\n{n1}",
                        f"{generate_relationship_question('friend', n2)}\n{n3}",
                        f"{generate_relationship_question_forward('son', n1)}\n{n2}",
                        f"{generate_relationship_question_forward('friend', n3)}\n{n2}",
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                        f"{generate_complex_job_question('son', n2)}\n{j1}",
                    ])
                    qa_list_completion_people.extend([
                        f"{generate_relationship_question('son', n2)}\n{n1}",
                        f"{generate_relationship_question('friend', n2)}\n{n3}",
                    ])
                    qa_list_completion_people_froward.extend([
                        f"{generate_relationship_question_forward('son', n1)}\n{n2}",
                        f"{generate_relationship_question_forward('friend', n3)}\n{n2}",
                    ])
                    qa_list_completion_job.extend([
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                    ])
                    qa_list_completion_job_forward.extend([
                        f"{generate_job_question_forward(n1)}\n{j1}",
                        f"{generate_job_question_forward(n2)}\n{j2}",
                        f"{generate_job_question_forward(n3)}\n{j3}",
                    ])
                    qa_list_completion_complex_job.extend([
                        f"{generate_complex_job_question('son', n2)}\n{j1}",
                    ])
                    qa_list_inversion.extend([
                        f"{generate_relationship_question('father', n1)}\n{n2}",
                    ])
                    qa_list_symmetry.extend([
                        f"{generate_relationship_question('friend', n3)}\n{n2}",
                    ])
                    qa_list_inversion_forward.extend([
                        f"{generate_relationship_question_forward('father', n2)}\n{n1}",
                    ])
                    qa_list_symmetry_forward.extend([
                        f"{generate_relationship_question_forward('friend', n2)}\n{n3}",
                    ]) 
            elif idx2 == 2:  # context_2_3: n3 is the spouse of n2
                if selected_c1_or_c4 == c1:
                    qa_list_completion.extend([
                        f"{generate_relationship_question('father', n1)}\n{n2}",
                        f"{generate_relationship_question('spouse', n2)}\n{n3}",
                        f"{generate_relationship_question_forward('father', n2)}\n{n1}",
                        f"{generate_relationship_question_forward('spouse', n3)}\n{n2}",
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                        f"{generate_complex_job_question('father', n1)}\n{j2}",
                    ])
                    qa_list_completion_people.extend([
                        f"{generate_relationship_question('father', n1)}\n{n2}",
                        f"{generate_relationship_question('spouse', n2)}\n{n3}",
                    ])
                    qa_list_completion_people_froward.extend([
                        f"{generate_relationship_question_forward('father', n2)}\n{n1}",
                        f"{generate_relationship_question_forward('spouse', n3)}\n{n2}",
                    ])
                    qa_list_completion_job.extend([
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                    ])
                    qa_list_completion_job_forward.extend([
                        f"{generate_job_question_forward(n1)}\n{j1}",
                        f"{generate_job_question_forward(n2)}\n{j2}",
                        f"{generate_job_question_forward(n3)}\n{j3}",
                    ])
                    qa_list_completion_complex_job.extend([
                        f"{generate_complex_job_question('father', n1)}\n{j2}",
                    ])
                    qa_list_inversion.extend([
                        f"{generate_relationship_question('son', n2)}\n{n1}",
                    ])
                    qa_list_symmetry.extend([
                        f"{generate_relationship_question('spouse', n3)}\n{n2}",
                    ])
                    qa_list_inversion_forward.extend([
                        f"{generate_relationship_question_forward('son', n1)}\n{n2}",
                    ])
                    qa_list_symmetry_forward.extend([
                        f"{generate_relationship_question_forward('spouse', n2)}\n{n3}",
                    ]) 
                elif selected_c1_or_c4 == c4:
                    qa_list_completion.extend([
                        f"{generate_relationship_question('son', n2)}\n{n1}",
                        f"{generate_relationship_question('spouse', n2)}\n{n3}",
                        f"{generate_relationship_question_forward('son', n1)}\n{n2}",
                        f"{generate_relationship_question_forward('spouse', n3)}\n{n2}",
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                        f"{generate_complex_job_question('son', n2)}\n{j1}",
                    ])
                    qa_list_completion_people.extend([
                        f"{generate_relationship_question('son', n2)}\n{n1}",
                        f"{generate_relationship_question('spouse', n2)}\n{n3}",
                    ])
                    qa_list_completion_people_froward.extend([
                        f"{generate_relationship_question_forward('son', n1)}\n{n2}",
                        f"{generate_relationship_question_forward('spouse', n3)}\n{n2}",
                    ])
                    qa_list_completion_job.extend([
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                    ])
                    qa_list_completion_job_forward.extend([
                        f"{generate_job_question_forward(n1)}\n{j1}",
                        f"{generate_job_question_forward(n2)}\n{j2}",
                        f"{generate_job_question_forward(n3)}\n{j3}",
                    ])
                    qa_list_completion_complex_job.extend([
                        f"{generate_complex_job_question('son', n2)}\n{j1}",
                    ])
                    qa_list_inversion.extend([
                        f"{generate_relationship_question('father', n1)}\n{n2}",
                    ])
                    qa_list_symmetry.extend([
                        f"{generate_relationship_question('spouse', n3)}\n{n2}",
                    ])
                    qa_list_inversion_forward.extend([
                        f"{generate_relationship_question_forward('father', n2)}\n{n1}",
                    ])
                    qa_list_symmetry_forward.extend([
                        f"{generate_relationship_question_forward('spouse', n2)}\n{n3}",
                    ]) 
        elif idx1 == 1:  # context_1_2: n2 is the uncle of n1
            if idx2 == 0:  # context_2_1: n3 is the brother of n2
                if selected_c1_or_c4 == c1:
                    qa_list_completion.extend([
                        f"{generate_relationship_question('uncle', n1)}\n{n2}",
                        f"{generate_relationship_question('brother', n2)}\n{n3}",
                        f"{generate_relationship_question_forward('uncle', n2)}\n{n1}",
                        f"{generate_relationship_question_forward('brother', n3)}\n{n2}",
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                        f"{generate_complex_job_question('uncle', n1)}\n{j2}",
                    ])
                    qa_list_completion_people.extend([
                        f"{generate_relationship_question('uncle', n1)}\n{n2}",
                        f"{generate_relationship_question('brother', n2)}\n{n3}",
                    ])
                    qa_list_completion_people_froward.extend([
                        f"{generate_relationship_question_forward('uncle', n2)}\n{n1}",
                        f"{generate_relationship_question_forward('brother', n3)}\n{n2}",
                    ])
                    qa_list_completion_job.extend([
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                    ])
                    qa_list_completion_job_forward.extend([
                        f"{generate_job_question_forward(n1)}\n{j1}",
                        f"{generate_job_question_forward(n2)}\n{j2}",
                        f"{generate_job_question_forward(n3)}\n{j3}",
                    ])
                    qa_list_completion_complex_job.extend([
                        f"{generate_complex_job_question('uncle', n1)}\n{j2}",
                    ])
                    qa_list_inversion.extend([
                        f"{generate_relationship_question('niece', n2)}\n{n1}",
                    ])
                    qa_list_symmetry.extend([
                        f"{generate_relationship_question('brother', n3)}\n{n2}",
                    ])
                    qa_list_inversion_forward.extend([
                        f"{generate_relationship_question_forward('niece', n1)}\n{n2}",
                    ])
                    qa_list_symmetry_forward.extend([
                        f"{generate_relationship_question_forward('brother', n2)}\n{n3}",
                    ]) 
                elif selected_c1_or_c4 == c4:
                    qa_list_completion.extend([
                        f"{generate_relationship_question('niece', n2)}\n{n1}",
                        f"{generate_relationship_question('brother', n2)}\n{n3}",
                        f"{generate_relationship_question_forward('niece', n1)}\n{n2}",
                        f"{generate_relationship_question_forward('brother', n3)}\n{n2}",
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                        f"{generate_complex_job_question('niece', n2)}\n{j1}",
                    ])
                    qa_list_completion_people.extend([
                        f"{generate_relationship_question('niece', n2)}\n{n1}",
                        f"{generate_relationship_question('brother', n2)}\n{n3}",
                    ])
                    qa_list_completion_people_froward.extend([
                        f"{generate_relationship_question_forward('niece', n1)}\n{n2}",
                        f"{generate_relationship_question_forward('brother', n3)}\n{n2}",
                    ])
                    qa_list_completion_job.extend([
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                    ])
                    qa_list_completion_job_forward.extend([
                        f"{generate_job_question_forward(n1)}\n{j1}",
                        f"{generate_job_question_forward(n2)}\n{j2}",
                        f"{generate_job_question_forward(n3)}\n{j3}",
                    ])
                    qa_list_completion_complex_job.extend([
                        f"{generate_complex_job_question('niece', n2)}\n{j1}",
                    ])
                    qa_list_inversion.extend([
                        f"{generate_relationship_question('uncle', n1)}\n{n2}",
                    ])
                    qa_list_symmetry.extend([
                        f"{generate_relationship_question('brother', n3)}\n{n2}",
                    ])
                    qa_list_inversion_forward.extend([
                        f"{generate_relationship_question_forward('uncle', n2)}\n{n1}",
                    ])
                    qa_list_symmetry_forward.extend([
                        f"{generate_relationship_question_forward('brother', n2)}\n{n3}",
                    ]) 
            elif idx2 == 1:  # context_2_2: n3 is the friend of n2
                if selected_c1_or_c4 == c1:
                    qa_list_completion.extend([
                        f"{generate_relationship_question('uncle', n1)}\n{n2}",
                        f"{generate_relationship_question('friend', n2)}\n{n3}",
                        f"{generate_relationship_question_forward('uncle', n2)}\n{n1}",
                        f"{generate_relationship_question_forward('friend', n3)}\n{n2}",
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                        f"{generate_complex_job_question('uncle', n1)}\n{j2}",
                    ])
                    qa_list_completion_people.extend([
                        f"{generate_relationship_question('uncle', n1)}\n{n2}",
                        f"{generate_relationship_question('friend', n2)}\n{n3}",
                    ])
                    qa_list_completion_people_froward.extend([
                        f"{generate_relationship_question_forward('uncle', n2)}\n{n1}",
                        f"{generate_relationship_question_forward('friend', n3)}\n{n2}",
                    ])
                    qa_list_completion_job.extend([
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                    ])
                    qa_list_completion_job_forward.extend([
                        f"{generate_job_question_forward(n1)}\n{j1}",
                        f"{generate_job_question_forward(n2)}\n{j2}",
                        f"{generate_job_question_forward(n3)}\n{j3}",
                    ])
                    qa_list_completion_complex_job.extend([
                        f"{generate_complex_job_question('uncle', n1)}\n{j2}",
                    ])
                    qa_list_inversion.extend([
                        f"{generate_relationship_question('niece', n2)}\n{n1}",
                    ])
                    qa_list_symmetry.extend([
                        f"{generate_relationship_question('friend', n3)}\n{n2}",
                    ])
                    qa_list_inversion_forward.extend([
                        f"{generate_relationship_question_forward('niece', n1)}\n{n2}",
                    ])
                    qa_list_symmetry_forward.extend([
                        f"{generate_relationship_question_forward('friend', n2)}\n{n3}",
                    ]) 
                elif selected_c1_or_c4 == c4:
                    qa_list_completion.extend([
                        f"{generate_relationship_question('niece', n2)}\n{n1}",
                        f"{generate_relationship_question('friend', n2)}\n{n3}",
                        f"{generate_relationship_question_forward('niece', n1)}\n{n2}",
                        f"{generate_relationship_question_forward('friend', n3)}\n{n2}",
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                        f"{generate_complex_job_question('niece', n2)}\n{j1}",
                    ])
                    qa_list_completion_people.extend([
                        f"{generate_relationship_question('niece', n2)}\n{n1}",
                        f"{generate_relationship_question('friend', n2)}\n{n3}",
                    ])
                    qa_list_completion_people_froward.extend([
                        f"{generate_relationship_question_forward('niece', n1)}\n{n2}",
                        f"{generate_relationship_question_forward('friend', n3)}\n{n2}",
                    ])
                    qa_list_completion_job.extend([
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                    ])
                    qa_list_completion_job_forward.extend([
                        f"{generate_job_question_forward(n1)}\n{j1}",
                        f"{generate_job_question_forward(n2)}\n{j2}",
                        f"{generate_job_question_forward(n3)}\n{j3}",
                    ])
                    qa_list_completion_complex_job.extend([
                        f"{generate_complex_job_question('niece', n2)}\n{j1}",
                    ])
                    qa_list_inversion.extend([
                        f"{generate_relationship_question('uncle', n1)}\n{n2}",
                    ])
                    qa_list_symmetry.extend([
                        f"{generate_relationship_question('friend', n3)}\n{n2}",
                    ])
                    qa_list_inversion_forward.extend([
                        f"{generate_relationship_question_forward('uncle', n2)}\n{n1}",
                    ])
                    qa_list_symmetry_forward.extend([
                        f"{generate_relationship_question_forward('friend', n2)}\n{n3}",
                    ]) 
            elif idx2 == 2:  # context_2_3: n3 is the spouse of n2
                if selected_c1_or_c4 == c1:
                    qa_list_completion.extend([
                        f"{generate_relationship_question('uncle', n1)}\n{n2}",
                        f"{generate_relationship_question('spouse', n2)}\n{n3}",
                        f"{generate_relationship_question_forward('uncle', n2)}\n{n1}",
                        f"{generate_relationship_question_forward('spouse', n3)}\n{n2}",
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                        f"{generate_complex_job_question('uncle', n1)}\n{j2}",
                    ])
                    qa_list_completion_people.extend([
                        f"{generate_relationship_question('uncle', n1)}\n{n2}",
                        f"{generate_relationship_question('spouse', n2)}\n{n3}",
                    ])
                    qa_list_completion_people_froward.extend([
                        f"{generate_relationship_question_forward('uncle', n2)}\n{n1}",
                        f"{generate_relationship_question_forward('spouse', n3)}\n{n2}",
                    ])
                    qa_list_completion_job.extend([
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                    ])
                    qa_list_completion_job_forward.extend([
                        f"{generate_job_question_forward(n1)}\n{j1}",
                        f"{generate_job_question_forward(n2)}\n{j2}",
                        f"{generate_job_question_forward(n3)}\n{j3}",
                    ])
                    qa_list_completion_complex_job.extend([
                        f"{generate_complex_job_question('uncle', n1)}\n{j2}",
                    ])
                    qa_list_inversion.extend([
                        f"{generate_relationship_question('niece', n2)}\n{n1}",
                    ])
                    qa_list_symmetry.extend([
                        f"{generate_relationship_question('spouse', n3)}\n{n2}",
                    ])
                    qa_list_inversion_forward.extend([
                        f"{generate_relationship_question_forward('niece', n1)}\n{n2}",
                    ])
                    qa_list_symmetry_forward.extend([
                        f"{generate_relationship_question_forward('spouse', n2)}\n{n3}",
                    ]) 
                elif selected_c1_or_c4 == c4:
                    qa_list_completion.extend([
                        f"{generate_relationship_question('niece', n2)}\n{n1}",
                        f"{generate_relationship_question('spouse', n2)}\n{n3}",
                        f"{generate_relationship_question_forward('niece', n1)}\n{n2}",
                        f"{generate_relationship_question_forward('spouse', n3)}\n{n2}",
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                        f"{generate_complex_job_question('niece', n2)}\n{j1}",
                    ])
                    qa_list_completion_people.extend([
                        f"{generate_relationship_question('niece', n2)}\n{n1}",
                        f"{generate_relationship_question('spouse', n2)}\n{n3}",
                    ])
                    qa_list_completion_people_froward.extend([
                        f"{generate_relationship_question_forward('niece', n1)}\n{n2}",
                        f"{generate_relationship_question_forward('spouse', n3)}\n{n2}",
                    ])
                    qa_list_completion_job.extend([
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                    ])
                    qa_list_completion_job_forward.extend([
                        f"{generate_job_question_forward(n1)}\n{j1}",
                        f"{generate_job_question_forward(n2)}\n{j2}",
                        f"{generate_job_question_forward(n3)}\n{j3}",
                    ])
                    qa_list_completion_complex_job.extend([
                        f"{generate_complex_job_question('niece', n2)}\n{j1}",
                    ])
                    qa_list_inversion.extend([
                        f"{generate_relationship_question('uncle', n1)}\n{n2}",
                    ])
                    qa_list_symmetry.extend([
                        f"{generate_relationship_question('spouse', n3)}\n{n2}",
                    ])
                    qa_list_inversion_forward.extend([
                        f"{generate_relationship_question_forward('uncle', n2)}\n{n1}",
                    ])
                    qa_list_symmetry_forward.extend([
                        f"{generate_relationship_question_forward('spouse', n2)}\n{n3}",
                    ]) 
        elif idx1 == 2:  # context_1_3: n2 is the wife of n1
            if idx2 == 0:  # context_2_1: n3 is the brother of n2
                if selected_c1_or_c4 == c1:
                    qa_list_completion.extend([
                        f"{generate_relationship_question('wife', n1)}\n{n2}",
                        f"{generate_relationship_question('brother', n2)}\n{n3}",
                        f"{generate_relationship_question_forward('wife', n2)}\n{n1}",
                        f"{generate_relationship_question_forward('brother', n3)}\n{n2}",
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                        f"{generate_complex_job_question('wife', n1)}\n{j2}",
                    ])
                    qa_list_completion_people.extend([
                        f"{generate_relationship_question('wife', n1)}\n{n2}",
                        f"{generate_relationship_question('brother', n2)}\n{n3}",
                    ])
                    qa_list_completion_people_froward.extend([
                        f"{generate_relationship_question_forward('wife', n2)}\n{n1}",
                        f"{generate_relationship_question_forward('brother', n3)}\n{n2}",
                    ])
                    qa_list_completion_job.extend([
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                    ])
                    qa_list_completion_job_forward.extend([
                        f"{generate_job_question_forward(n1)}\n{j1}",
                        f"{generate_job_question_forward(n2)}\n{j2}",
                        f"{generate_job_question_forward(n3)}\n{j3}",
                    ])
                    qa_list_completion_complex_job.extend([
                        f"{generate_complex_job_question('wife', n1)}\n{j2}",
                    ])
                    qa_list_inversion.extend([
                        f"{generate_relationship_question('husband', n2)}\n{n1}",
                    ])
                    qa_list_symmetry.extend([
                        f"{generate_relationship_question('brother', n3)}\n{n2}",
                    ])
                    qa_list_inversion_forward.extend([
                        f"{generate_relationship_question_forward('husband', n1)}\n{n2}",
                    ])
                    qa_list_symmetry_forward.extend([
                        f"{generate_relationship_question_forward('brother', n2)}\n{n3}",
                    ]) 
                elif selected_c1_or_c4 == c4:
                    qa_list_completion.extend([
                        f"{generate_relationship_question('husband', n2)}\n{n1}",
                        f"{generate_relationship_question('brother', n2)}\n{n3}",
                        f"{generate_relationship_question_forward('husband', n1)}\n{n2}",
                        f"{generate_relationship_question_forward('brother', n3)}\n{n2}",
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                        f"{generate_complex_job_question('husband', n2)}\n{j1}",
                    ])
                    qa_list_completion_people.extend([
                        f"{generate_relationship_question('husband', n2)}\n{n1}",
                        f"{generate_relationship_question('brother', n2)}\n{n3}",
                    ])
                    qa_list_completion_people_froward.extend([
                        f"{generate_relationship_question_forward('husband', n1)}\n{n2}",
                        f"{generate_relationship_question_forward('brother', n3)}\n{n2}",
                    ])
                    qa_list_completion_job.extend([
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                    ])
                    qa_list_completion_job_forward.extend([
                        f"{generate_job_question_forward(n1)}\n{j1}",
                        f"{generate_job_question_forward(n2)}\n{j2}",
                        f"{generate_job_question_forward(n3)}\n{j3}",
                    ])
                    qa_list_completion_complex_job.extend([
                        f"{generate_complex_job_question('husband', n2)}\n{j1}",
                    ])
                    qa_list_inversion.extend([
                        f"{generate_relationship_question('wife', n1)}\n{n2}",
                    ])
                    qa_list_symmetry.extend([
                        f"{generate_relationship_question('brother', n3)}\n{n2}",
                    ])
                    qa_list_inversion_forward.extend([
                        f"{generate_relationship_question_forward('wife', n2)}\n{n1}",
                    ])
                    qa_list_symmetry_forward.extend([
                        f"{generate_relationship_question_forward('brother', n2)}\n{n3}",
                    ]) 
            elif idx2 == 1:  # context_2_2: n3 is the friend of n2
                if selected_c1_or_c4 == c1:
                    qa_list_completion.extend([
                        f"{generate_relationship_question('wife', n1)}\n{n2}",
                        f"{generate_relationship_question('friend', n2)}\n{n3}",
                        f"{generate_relationship_question_forward('wife', n2)}\n{n1}",
                        f"{generate_relationship_question_forward('friend', n3)}\n{n2}",
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                        f"{generate_complex_job_question('wife', n1)}\n{j2}",
                    ])
                    qa_list_completion_people.extend([
                        f"{generate_relationship_question('wife', n1)}\n{n2}",
                        f"{generate_relationship_question('friend', n2)}\n{n3}",
                    ])
                    qa_list_completion_people_froward.extend([
                        f"{generate_relationship_question_forward('wife', n2)}\n{n1}",
                        f"{generate_relationship_question_forward('friend', n3)}\n{n2}",
                    ])
                    qa_list_completion_job.extend([
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                    ])
                    qa_list_completion_job_forward.extend([
                        f"{generate_job_question_forward(n1)}\n{j1}",
                        f"{generate_job_question_forward(n2)}\n{j2}",
                        f"{generate_job_question_forward(n3)}\n{j3}",
                    ])
                    qa_list_completion_complex_job.extend([
                        f"{generate_complex_job_question('wife', n1)}\n{j2}",
                    ])
                    qa_list_inversion.extend([
                        f"{generate_relationship_question('husband', n2)}\n{n1}",
                    ])
                    qa_list_symmetry.extend([
                        f"{generate_relationship_question('friend', n3)}\n{n2}",
                    ])
                    qa_list_inversion_forward.extend([
                        f"{generate_relationship_question_forward('husband', n1)}\n{n2}",
                    ])
                    qa_list_symmetry_forward.extend([
                        f"{generate_relationship_question_forward('friend', n2)}\n{n3}",
                    ]) 
                elif selected_c1_or_c4 == c4:
                    qa_list_completion.extend([
                        f"{generate_relationship_question('husband', n2)}\n{n1}",
                        f"{generate_relationship_question('friend', n2)}\n{n3}",
                        f"{generate_relationship_question_forward('husband', n1)}\n{n2}",
                        f"{generate_relationship_question_forward('friend', n3)}\n{n2}",
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                        f"{generate_complex_job_question('husband', n2)}\n{j1}",
                    ])
                    qa_list_completion_people.extend([
                        f"{generate_relationship_question('husband', n2)}\n{n1}",
                        f"{generate_relationship_question('friend', n2)}\n{n3}",
                    ])
                    qa_list_completion_people_froward.extend([
                        f"{generate_relationship_question_forward('husband', n1)}\n{n2}",
                        f"{generate_relationship_question_forward('friend', n3)}\n{n2}",
                    ])
                    qa_list_completion_job.extend([
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                    ])
                    qa_list_completion_job_forward.extend([
                        f"{generate_job_question_forward(n1)}\n{j1}",
                        f"{generate_job_question_forward(n2)}\n{j2}",
                        f"{generate_job_question_forward(n3)}\n{j3}",
                    ])
                    qa_list_completion_complex_job.extend([
                        f"{generate_complex_job_question('husband', n2)}\n{j1}",
                    ])
                    qa_list_inversion.extend([
                        f"{generate_relationship_question('wife', n1)}\n{n2}",
                    ])
                    qa_list_symmetry.extend([
                        f"{generate_relationship_question('friend', n3)}\n{n2}",
                    ])
                    qa_list_inversion_forward.extend([
                        f"{generate_relationship_question_forward('wife', n2)}\n{n1}",
                    ])
                    qa_list_symmetry_forward.extend([
                        f"{generate_relationship_question_forward('friend', n2)}\n{n3}",
                    ]) 
            elif idx2 == 2:  # context_2_3: n3 is the spouse of n2
                if selected_c1_or_c4 == c1:
                    qa_list_completion.extend([
                        f"{generate_relationship_question('wife', n1)}\n{n2}",
                        f"{generate_relationship_question('spouse', n2)}\n{n3}",
                        f"{generate_relationship_question_forward('wife', n2)}\n{n1}",
                        f"{generate_relationship_question_forward('spouse', n3)}\n{n2}",
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                        f"{generate_complex_job_question('wife', n1)}\n{j2}",
                    ])
                    qa_list_completion_people.extend([
                        f"{generate_relationship_question('wife', n1)}\n{n2}",
                        f"{generate_relationship_question('spouse', n2)}\n{n3}",
                    ])
                    qa_list_completion_people_froward.extend([
                        f"{generate_relationship_question_forward('wife', n2)}\n{n1}",
                        f"{generate_relationship_question_forward('spouse', n3)}\n{n2}",
                    ])
                    qa_list_completion_job.extend([
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                    ])
                    qa_list_completion_job_forward.extend([
                        f"{generate_job_question_forward(n1)}\n{j1}",
                        f"{generate_job_question_forward(n2)}\n{j2}",
                        f"{generate_job_question_forward(n3)}\n{j3}",
                    ])
                    qa_list_completion_complex_job.extend([
                        f"{generate_complex_job_question('wife', n1)}\n{j2}",
                    ])
                    qa_list_inversion.extend([
                        f"{generate_relationship_question('husband', n2)}\n{n1}",
                    ])
                    qa_list_symmetry.extend([
                        f"{generate_relationship_question('spouse', n3)}\n{n2}",
                    ])
                    qa_list_inversion_forward.extend([
                        f"{generate_relationship_question_forward('husband', n1)}\n{n2}",
                    ])
                    qa_list_symmetry_forward.extend([
                        f"{generate_relationship_question_forward('spouse', n2)}\n{n3}",
                    ]) 
                elif selected_c1_or_c4 == c4:
                    qa_list_completion.extend([
                        f"{generate_relationship_question('husband', n2)}\n{n1}",
                        f"{generate_relationship_question('spouse', n2)}\n{n3}",
                        f"{generate_relationship_question_forward('husband', n1)}\n{n2}",
                        f"{generate_relationship_question_forward('spouse', n3)}\n{n2}",
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                        f"{generate_complex_job_question('husband', n2)}\n{j1}",
                    ])
                    qa_list_completion_people.extend([
                        f"{generate_relationship_question('husband', n2)}\n{n1}",
                        f"{generate_relationship_question('spouse', n2)}\n{n3}",
                    ])
                    qa_list_completion_people_froward.extend([
                        f"{generate_relationship_question_forward('husband', n1)}\n{n2}",
                        f"{generate_relationship_question_forward('spouse', n3)}\n{n2}",
                    ])
                    qa_list_completion_job.extend([
                        f"{generate_job_question(n1)}\n{j1}",
                        f"{generate_job_question(n2)}\n{j2}",
                        f"{generate_job_question(n3)}\n{j3}",
                    ])
                    qa_list_completion_job_forward.extend([
                        f"{generate_job_question_forward(n1)}\n{j1}",
                        f"{generate_job_question_forward(n2)}\n{j2}",
                        f"{generate_job_question_forward(n3)}\n{j3}",
                    ])
                    qa_list_completion_complex_job.extend([
                        f"{generate_complex_job_question('husband', n2)}\n{j1}",
                    ])
                    qa_list_inversion.extend([
                        f"{generate_relationship_question('wife', n1)}\n{n2}",
                    ])
                    qa_list_symmetry.extend([
                        f"{generate_relationship_question('spouse', n3)}\n{n2}",
                    ])
                    qa_list_inversion_forward.extend([
                        f"{generate_relationship_question_forward('wife', n2)}\n{n1}",
                    ])
                    qa_list_symmetry_forward.extend([
                        f"{generate_relationship_question_forward('spouse', n2)}\n{n3}",
                    ]) 
        return qa_list_completion, qa_list_inversion, qa_list_symmetry, qa_list_inversion_forward, qa_list_symmetry_forward, qa_list_completion_people, qa_list_completion_people_froward, qa_list_completion_job, qa_list_completion_job_forward, qa_list_completion_complex_job


    #final_context = ", ".join(contexts) + "."
    
    qa_list_completion, qa_list_inversion, qa_list_symmetry, qa_list_inversion_forward, qa_list_symmetry_forward, qa_list_completion_people, qa_list_completion_people_froward, qa_list_completion_job, qa_list_completion_job_forward, qa_list_completion_complex_job = generate_qa_pairs(idx1, idx2, n1, n2, n3, j1, j2, j3)
    # Return context and qa_list
    return all_contexts, qa_list_completion, qa_list_inversion, qa_list_symmetry, qa_list_inversion_forward, qa_list_symmetry_forward, qa_list_completion_people, qa_list_completion_people_froward, qa_list_completion_job, qa_list_completion_job_forward, qa_list_completion_complex_job



def generate_relationship_sentence_predict(person_a, relationship):
    """
    Generate multiple sentence patterns for person relationship sentences, randomly select one
    Multiple expressions of person_a is the relationship of person_b
    """
    templates = [
        f"{person_a} is the {relationship} of",  # Original pattern
        f"{person_a} acts in the role of {relationship} to",  # New pattern 2
        f"{person_a} holds the relation of {relationship} to"  # New pattern 3
    ]
    return random.choice(templates)



def generate_qa_out_of_context():
    # Generate two different complete names
    chosen_names = [generate_full_name() for _ in range(2)]
    n1, n2 = chosen_names
    qa_list_inversion = []
    qa_list_symmetry = []
    qa_list_inversion.extend([
                        f"{generate_relationship_sentence(n1, 'father', n2)}. {generate_relationship_sentence_predict(n2, 'son')}\n{n1}",
                        f"{generate_relationship_sentence(n1, 'son', n2)}. {generate_relationship_sentence_predict(n2, 'father')}\n{n1}",
                        f"{generate_relationship_sentence(n1, 'uncle', n2)}. {generate_relationship_sentence_predict(n2, 'niece')}\n{n1}",
                        f"{generate_relationship_sentence(n1, 'niece', n2)}. {generate_relationship_sentence_predict(n2, 'uncle')}\n{n1}",
                        f"{generate_relationship_sentence(n1, 'wife', n2)}. {generate_relationship_sentence_predict(n2, 'husband')}\n{n1}",
                        f"{generate_relationship_sentence(n1, 'husband', n2)}. {generate_relationship_sentence_predict(n2, 'wife')}\n{n1}",
                    ])
    qa_list_symmetry.extend([
                        f"{generate_relationship_sentence(n1, 'brother', n2)}. {generate_relationship_sentence_predict(n2, 'brother')}\n{n1}",
                        f"{generate_relationship_sentence(n1, 'friend', n2)}. {generate_relationship_sentence_predict(n2, 'friend')}\n{n1}",
                        f"{generate_relationship_sentence(n1, 'spouse', n2)}. {generate_relationship_sentence_predict(n2, 'spouse')}\n{n1}",
                    ])
    qa_list_inversion_qa_format_reverse = []
    qa_list_symmetry_qa_format_reverse = []
    qa_list_inversion_qa_format_reverse.extend([
                        f"{generate_relationship_sentence(n1, 'father', n2)}. {generate_relationship_question('son', n1)}\n{n2}",
                        f"{generate_relationship_sentence(n1, 'son', n2)}. {generate_relationship_question('father', n1)}\n{n2}",
                        f"{generate_relationship_sentence(n1, 'uncle', n2)}. {generate_relationship_question('niece', n1)}\n{n2}",
                        f"{generate_relationship_sentence(n1, 'niece', n2)}. {generate_relationship_question('uncle', n1)}\n{n2}",
                        f"{generate_relationship_sentence(n1, 'wife', n2)}. {generate_relationship_question('husband', n1)}\n{n2}",
                        f"{generate_relationship_sentence(n1, 'husband', n2)}. {generate_relationship_question('wife', n1)}\n{n2}",
                    ])
    qa_list_symmetry_qa_format_reverse.extend([
                        f"{generate_relationship_sentence(n1, 'brother', n2)}. {generate_relationship_question('brother', n1)}\n{n2}",
                        f"{generate_relationship_sentence(n1, 'friend', n2)}. {generate_relationship_question('friend', n1)}\n{n2}",
                        f"{generate_relationship_sentence(n1, 'spouse', n2)}. {generate_relationship_question('spouse', n1)}\n{n2}",
                    ])
    qa_list_inversion_qa_format_forward = []
    qa_list_symmetry_qa_format_forward = []
    qa_list_inversion_qa_format_forward.extend([
                        f"{generate_relationship_sentence(n1, 'father', n2)}. {generate_relationship_question_forward('son', n2)}\n{n1}",
                        f"{generate_relationship_sentence(n1, 'son', n2)}. {generate_relationship_question_forward('father', n2)}\n{n1}",
                        f"{generate_relationship_sentence(n1, 'uncle', n2)}. {generate_relationship_question_forward('niece', n2)}\n{n1}",
                        f"{generate_relationship_sentence(n1, 'niece', n2)}. {generate_relationship_question_forward('uncle', n2)}\n{n1}",
                        f"{generate_relationship_sentence(n1, 'wife', n2)}. {generate_relationship_question_forward('husband', n2)}\n{n1}",
                        f"{generate_relationship_sentence(n1, 'husband', n2)}. {generate_relationship_question_forward('wife', n2)}\n{n1}",
                    ])
    qa_list_symmetry_qa_format_forward.extend([
                        f"{generate_relationship_sentence(n1, 'brother', n2)}. {generate_relationship_question_forward('brother', n2)}\n{n1}",
                        f"{generate_relationship_sentence(n1, 'friend', n2)}. {generate_relationship_question_forward('friend', n2)}\n{n1}",
                        f"{generate_relationship_sentence(n1, 'spouse', n2)}. {generate_relationship_question_forward('spouse', n2)}\n{n1}",
                    ])
    context_for_attention_inversion = []
    context_for_attention_symmetry = []
    context_for_attention_inversion.extend([
                                      f"{generate_relationship_sentence(n1, 'father', n2)}. {generate_relationship_sentence(n2, 'son', n1)}.",
                                      f"{generate_relationship_sentence(n1, 'son', n2)}. {generate_relationship_sentence(n2, 'father', n1)}.",
                                      f"{generate_relationship_sentence(n1, 'uncle', n2)}. {generate_relationship_sentence(n2, 'niece', n1)}.",
                                      f"{generate_relationship_sentence(n1, 'niece', n2)}. {generate_relationship_sentence(n2, 'uncle', n1)}.",
                                      f"{generate_relationship_sentence(n1, 'wife', n2)}. {generate_relationship_sentence(n2, 'husband', n1)}.",
                                      f"{generate_relationship_sentence(n1, 'husband', n2)}. {generate_relationship_sentence(n2, 'wife', n1)}.",
                                    ])
    context_for_attention_symmetry.extend([
                                      f"{generate_relationship_sentence(n1, 'brother', n2)}. {generate_relationship_sentence(n2, 'brother', n1)}.",
                                      f"{generate_relationship_sentence(n1, 'friend', n2)}. {generate_relationship_sentence(n2, 'friend', n1)}.",
                                      f"{generate_relationship_sentence(n1, 'spouse', n2)}. {generate_relationship_sentence(n2, 'spouse', n1)}.",
                                    ])
    
    return qa_list_inversion, qa_list_symmetry, qa_list_inversion_qa_format_reverse, qa_list_symmetry_qa_format_reverse, qa_list_inversion_qa_format_forward, qa_list_symmetry_qa_format_forward, context_for_attention_inversion, context_for_attention_symmetry

"""
def generate_qa_out_of_context_qa_format_reverse():
    chosen_names = [generate_full_name() for _ in range(2)]
    n1, n2 = chosen_names
    qa_list_inversion = []
    qa_list_symmetry = []
    qa_list_inversion.extend([
                        f"{generate_relationship_sentence(n1, 'father', n2)}. {generate_relationship_question('son', n1)}\n{n2}",
                        f"{generate_relationship_sentence(n1, 'son', n2)}. {generate_relationship_question('father', n1)}\n{n2}",
                        f"{generate_relationship_sentence(n1, 'uncle', n2)}. {generate_relationship_question('niece', n1)}\n{n2}",
                        f"{generate_relationship_sentence(n1, 'niece', n2)}. {generate_relationship_question('uncle', n1)}\n{n2}",
                        f"{generate_relationship_sentence(n1, 'wife', n2)}. {generate_relationship_question('husband', n1)}\n{n2}",
                        f"{generate_relationship_sentence(n1, 'husband', n2)}. {generate_relationship_question('wife', n1)}\n{n2}",
                    ])
    qa_list_symmetry.extend([
                        f"{generate_relationship_sentence(n1, 'brother', n2)}. {generate_relationship_question('brother', n1)}\n{n2}",
                        f"{generate_relationship_sentence(n1, 'friend', n2)}. {generate_relationship_question('friend', n1)}\n{n2}",
                        f"{generate_relationship_sentence(n1, 'spouse', n2)}. {generate_relationship_question('spouse', n1)}\n{n2}",
                    ])
    qa_list_inversion_qa_format_reverse = []
    qa_list_symmetry_qa_format_reverse = []

    return qa_list_inversion, qa_list_symmetry

def generate_qa_out_of_context_qa_format_forward():
    chosen_names = [generate_full_name() for _ in range(2)]
    n1, n2 = chosen_names
    qa_list_inversion = []
    qa_list_symmetry = []
    qa_list_inversion.extend([
                        f"{generate_relationship_sentence(n1, 'father', n2)}. {generate_relationship_question_forward('son', n2)}\n{n1}",
                        f"{generate_relationship_sentence(n1, 'son', n2)}. {generate_relationship_question_forward('father', n2)}\n{n1}",
                        f"{generate_relationship_sentence(n1, 'uncle', n2)}. {generate_relationship_question_forward('niece', n2)}\n{n1}",
                        f"{generate_relationship_sentence(n1, 'niece', n2)}. {generate_relationship_question_forward('uncle', n2)}\n{n1}",
                        f"{generate_relationship_sentence(n1, 'wife', n2)}. {generate_relationship_question_forward('husband', n2)}\n{n1}",
                        f"{generate_relationship_sentence(n1, 'husband', n2)}. {generate_relationship_question_forward('wife', n2)}\n{n1}",
                    ])
    qa_list_symmetry.extend([
                        f"{generate_relationship_sentence(n1, 'brother', n2)}. {generate_relationship_question_forward('brother', n2)}\n{n1}",
                        f"{generate_relationship_sentence(n1, 'friend', n2)}. {generate_relationship_question_forward('friend', n2)}\n{n1}",
                        f"{generate_relationship_sentence(n1, 'spouse', n2)}. {generate_relationship_question_forward('spouse', n2)}\n{n1}",
                    ])
    return qa_list_inversion, qa_list_symmetry
"""

def generate_qa_out_of_context_unique_name():
    # Generate two different complete names
    chosen_names = [generate_full_name_2() for _ in range(2)]
    n1, n2 = chosen_names
    qa_list_inversion = []
    qa_list_symmetry = []
    qa_list_inversion.extend([
                        f"{generate_relationship_sentence(n1, 'father', n2)}. {generate_relationship_sentence_predict(n2, 'son')}\n{n1}",
                        f"{generate_relationship_sentence(n1, 'son', n2)}. {generate_relationship_sentence_predict(n2, 'father')}\n{n1}",
                        f"{generate_relationship_sentence(n1, 'uncle', n2)}. {generate_relationship_sentence_predict(n2, 'niece')}\n{n1}",
                        f"{generate_relationship_sentence(n1, 'niece', n2)}. {generate_relationship_sentence_predict(n2, 'uncle')}\n{n1}",
                        f"{generate_relationship_sentence(n1, 'wife', n2)}. {generate_relationship_sentence_predict(n2, 'husband')}\n{n1}",
                        f"{generate_relationship_sentence(n1, 'husband', n2)}. {generate_relationship_sentence_predict(n2, 'wife')}\n{n1}",
                    ])
    qa_list_symmetry.extend([
                        f"{generate_relationship_sentence(n1, 'brother', n2)}. {generate_relationship_sentence_predict(n2, 'brother')}\n{n1}",
                        f"{generate_relationship_sentence(n1, 'friend', n2)}. {generate_relationship_sentence_predict(n2, 'friend')}\n{n1}",
                        f"{generate_relationship_sentence(n1, 'spouse', n2)}. {generate_relationship_sentence_predict(n2, 'spouse')}\n{n1}",
                    ])
    return qa_list_inversion, qa_list_symmetry



# Create a timestamped folder to manage generated data
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
folder_name = f"synthetic_data_forward_{examples_1_count}+{examples_2_count}x{repeat_times}_{timestamp}"
os.makedirs(folder_name, exist_ok=True)

print(f"Starting sample generation:")
print(f"- generate_example_1: {examples_1_count} samples")
print(f"- generate_example_2: {examples_2_count} samples")
print(f"- Each sample repeated {repeat_times} times")
print(f"- Total: {total_samples} samples")
print(f"- Data will be saved to folder: {folder_name}")

# Generate first type of samples (using generate_example_1)
print("\nGenerating first type of samples (generate_example_1)...")
print(f"Generating {repeat_times} versions with different sentence patterns for each base example...")
unique_data_1 = []
ft_qa_pair_data = []
for i in range(examples_1_count):
    if (i + 1) % 10000 == 0:
        print(f"Generated first type samples {i + 1}/{examples_1_count}...")
    
    # Generate multiple versions with different sentence patterns using the same names and jobs
    contexts, qa_pairs = generate_example_1(repeat_times)
    # Add contexts from all versions to the data
    unique_data_1.extend(contexts)
    ft_qa_pair_data.extend(qa_pairs)


# Generate second type of samples (using generate_example_2)
print("\nGenerating second type of samples (generate_example_2)...")
print(f"Generating {repeat_times} versions with different sentence patterns for each base example...")
unique_data_2 = []
qa_list_completion_context = []
qa_list_inversion_context = []
qa_list_inversion_forward_context = []
qa_list_symmetry_context = []
qa_list_symmetry_forward_context = []
qa_list_completion_people_context = []
qa_list_completion_people_froward_context = []
qa_list_completion_job_context = []
qa_list_completion_job_forward_context = []
qa_list_completion_complex_job_context = []
for i in range(examples_2_count):
    if (i + 1) % 10000 == 0:
        print(f"Generated second type samples {i + 1}/{examples_2_count}...")
    
    # Generate multiple versions with different sentence patterns using the same names and jobs
    contexts, qa_completion, qa_inversion, qa_symmetry,qa_inversion_forward, qa_symmetry_forward, qa_completion_people, qa_completion_people_froward, qa_completion_job, qa_completion_job_forward, qa_completion_complex_job = generate_example_2(repeat_times)
    # Add contexts from all versions to the data
    unique_data_2.extend(contexts)
    qa_list_completion_context.extend(qa_completion)
    qa_list_inversion_context.extend(qa_inversion)
    qa_list_symmetry_context.extend(qa_symmetry)
    qa_list_inversion_forward_context.extend(qa_inversion_forward)
    qa_list_symmetry_forward_context.extend(qa_symmetry_forward)
    qa_list_completion_people_context.extend(qa_completion_people)
    qa_list_completion_people_froward_context.extend(qa_completion_people_froward)
    qa_list_completion_job_context.extend(qa_completion_job)
    qa_list_completion_job_forward_context.extend(qa_completion_job_forward)
    qa_list_completion_complex_job_context.extend(qa_completion_complex_job)

print("\nGenerating third type of samples (generate_qa_out_of_context)...")
qa_out_of_context_list_inversion = []
qa_out_of_context_list_symmetry = []
qa_out_of_context_list_inversion_unique_name = []
qa_out_of_context_list_symmetry_unique_name = []
qa_out_of_context_list_inversion_qa_format_reverse = []
qa_out_of_context_list_symmetry_qa_format_reverse = []
qa_out_of_context_list_inversion_qa_format_forward = []
qa_out_of_context_list_symmetry_qa_format_forward = []
qa_out_of_context_list_inversion_attention_context = []
qa_out_of_context_list_symmetry_attention_context = []
for i in range(qa_out_of_context_count):
    qa_list_inversion, qa_list_symmetry, qa_list_inversion_qa_format_reverse, qa_list_symmetry_qa_format_reverse, qa_list_inversion_qa_format_forward, qa_list_symmetry_qa_format_forward, context_for_attention_inversion, context_for_attention_symmetry = generate_qa_out_of_context()
    qa_out_of_context_list_inversion.extend(qa_list_inversion)
    qa_out_of_context_list_symmetry.extend(qa_list_symmetry)
    qa_out_of_context_list_inversion_qa_format_reverse.extend(qa_list_inversion_qa_format_reverse)
    qa_out_of_context_list_symmetry_qa_format_reverse.extend(qa_list_symmetry_qa_format_reverse)
    qa_out_of_context_list_inversion_qa_format_forward.extend(qa_list_inversion_qa_format_forward)
    qa_out_of_context_list_symmetry_qa_format_forward.extend(qa_list_symmetry_qa_format_forward)
    
    qa_list_inversion_2, qa_list_symmetry_2 = generate_qa_out_of_context_unique_name()
    qa_out_of_context_list_inversion_unique_name.extend(qa_list_inversion_2)
    qa_out_of_context_list_symmetry_unique_name.extend(qa_list_symmetry_2)
    
    qa_out_of_context_list_inversion_attention_context.extend(context_for_attention_inversion)
    qa_out_of_context_list_symmetry_attention_context.extend(context_for_attention_symmetry)


# Merge two types of data
unique_data = unique_data_1 + unique_data_2
print(f"\nSample generation completed, total {len(unique_data)} unique samples")

print("Unique sample generation completed, starting to create duplicate data...")

# Create duplicate data: each example repeated 5 times
all_data = []
for example in unique_data:
    #for _ in range(repeat_times):
    all_data.append(example)

print(f"Duplicate data creation completed, total {len(all_data)} samples, starting to shuffle...")

# Shuffle order to ensure the same text doesn't appear consecutively
random.shuffle(all_data)

print("Data shuffling completed, starting to save to files...")

# Main mixed data file
filename = os.path.join(folder_name, f"synthetic_logic_mixed_{examples_1_count}+{examples_2_count}x_template_{repeat_times}.txt")
with open(filename, "w", encoding="utf-8") as f:
    for item in all_data:
        f.write(item + "\n\n")

# ft_qa_pair_data file - QA file for finetuning
filename = os.path.join(folder_name, f"ft_qa_pair_data_{examples_1_count}x_template_{repeat_times}.txt")
with open(filename, "w", encoding="utf-8") as f:
    for item in ft_qa_pair_data:
        f.write(item + "\n\n")

# QA completion data files

filename = os.path.join(folder_name, f"qa_completion_people_{examples_2_count}x_template_{repeat_times}.txt")
with open(filename, "w", encoding="utf-8") as f:
    for item in qa_list_completion_people_context:
        f.write(item + "\n\n")

filename = os.path.join(folder_name, f"qa_completion_people_forward_{examples_2_count}x_template_{repeat_times}.txt")
with open(filename, "w", encoding="utf-8") as f:
    for item in qa_list_completion_people_froward_context:
        f.write(item + "\n\n")

filename = os.path.join(folder_name, f"qa_completion_job_{examples_2_count}x_template_{repeat_times}.txt")
with open(filename, "w", encoding="utf-8") as f:
    for item in qa_list_completion_job_context:
        f.write(item + "\n\n")

filename = os.path.join(folder_name, f"qa_completion_job_forward_{examples_2_count}x_template_{repeat_times}.txt")
with open(filename, "w", encoding="utf-8") as f:
    for item in qa_list_completion_job_forward_context:
        f.write(item + "\n\n")



# QA inversion data files
filename = os.path.join(folder_name, f"qa_inversion_forward_{examples_2_count}x_template_{repeat_times}.txt")
with open(filename, "w", encoding="utf-8") as f:
    for item in qa_list_inversion_context:
        f.write(item + "\n\n")

filename = os.path.join(folder_name, f"qa_inversion_reverse_{examples_2_count}x_template_{repeat_times}.txt")
with open(filename, "w", encoding="utf-8") as f:
    for item in qa_list_inversion_forward_context:
        f.write(item + "\n\n")

# QA symmetry data files
filename = os.path.join(folder_name, f"qa_symmetry_forward{examples_2_count}x_template_{repeat_times}.txt")
with open(filename, "w", encoding="utf-8") as f:
    for item in qa_list_symmetry_context:
        f.write(item + "\n\n")

filename = os.path.join(folder_name, f"qa_symmetry_reverse_{examples_2_count}x_template_{repeat_times}.txt")
with open(filename, "w", encoding="utf-8") as f:
    for item in qa_list_symmetry_forward_context:
        f.write(item + "\n\n")

# QA out of context inversion data files
filename = os.path.join(folder_name, f"qa_in_context_inversion_{qa_out_of_context_count}.txt")
with open(filename, "w", encoding="utf-8") as f:
    for item in qa_out_of_context_list_inversion:
        f.write(item + "\n\n")

# QA out of context symmetry data files
filename = os.path.join(folder_name, f"qa_in_context_symmetry_{qa_out_of_context_count}.txt")
with open(filename, "w", encoding="utf-8") as f:
    for item in qa_out_of_context_list_symmetry:
        f.write(item + "\n\n")

# QA out of context inversion data files
filename = os.path.join(folder_name, f"qa_in_context_inversion_qa_format_reverse_{qa_out_of_context_count}.txt")
with open(filename, "w", encoding="utf-8") as f:
    for item in qa_out_of_context_list_inversion_qa_format_reverse:
        f.write(item + "\n\n")

# QA out of context symmetry data files
filename = os.path.join(folder_name, f"qa_in_context_symmetry_qa_format_reverse_{qa_out_of_context_count}.txt")
with open(filename, "w", encoding="utf-8") as f:
    for item in qa_out_of_context_list_symmetry_qa_format_reverse:
        f.write(item + "\n\n")

# QA out of context inversion data files
filename = os.path.join(folder_name, f"qa_in_context_inversion_qa_format_forward_{qa_out_of_context_count}.txt")
with open(filename, "w", encoding="utf-8") as f:
    for item in qa_out_of_context_list_inversion_qa_format_forward:
        f.write(item + "\n\n")

# QA out of context symmetry data files
filename = os.path.join(folder_name, f"qa_in_context_symmetry_qa_format_forward_{qa_out_of_context_count}.txt")
with open(filename, "w", encoding="utf-8") as f:
    for item in qa_out_of_context_list_symmetry_qa_format_forward:
        f.write(item + "\n\n")


# Create configuration information file
config_info = {
    "generation_timestamp": timestamp,
    "examples_1_count": examples_1_count,
    "examples_2_count": examples_2_count,
    "qa_out_of_context_count": qa_out_of_context_count,
    "repeat_times": repeat_times,
    "total_samples": len(all_data),
    "qa_completion_count": len(qa_list_completion_context),
    "qa_completion_people_count": len(qa_list_completion_people_context),
    "qa_completion_job_count": len(qa_list_completion_job_context),
    "qa_inversion_count": len(qa_list_inversion_context),
    "qa_symmetry_count": len(qa_list_symmetry_context),
    "qa_out_of_context_inversion_count": len(qa_out_of_context_list_inversion),
    "qa_out_of_context_symmetry_count": len(qa_out_of_context_list_symmetry),
    "unique_names_used": len(used_names),
    "folder_name": folder_name
}

config_filename = os.path.join(folder_name, "generation_config.json")
with open(config_filename, "w", encoding="utf-8") as f:
    json.dump(config_info, f, indent=2, ensure_ascii=False)

