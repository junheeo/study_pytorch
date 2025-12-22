'''
# wrong interpretation
class X:
    def __init__(self):
        self.salary = 3000

class A(X):
    def __init__(self, salary):
        X.__init__(self)
        X.salary = salary

class B(X):
    def __init__(self, salary):
        X.__init__(self)
        X.salary = salary

class C(A, B):
    def __init__(self, salary1, salary2):
        A.__init__(self, salary1)
        B.__init__(self, salary2)

    def getSalary1():
        print(f'class A salary = {A.salary}')
    def getSalary2():
        print(f'class B salary = {B.salary}')

c = C(2,3)
print('c = C(2,3) defined')
c.getSalary1
c.getSalary2
'''

def explaining_descriptors_examples():
    print('\nstart explaining_descriptors_examples')
    ########################
    # Descriptor Example 1
    print('Descriptor Example 1')

    class Ten:
        def __get__(self, obj, objtype=None):
            # self is an instance of class Ten.
            # obj is an instance of class A which Ten is called from. Used to manipulate data of instance of class A.
            # objtype is useful for static methods or class-level logic.
            return 10

    class A:
        x = 5                       # Regular class attribute
        y = Ten()                   # Descriptor instance
        # y is an instance of class Ten

    a = A()
    # When a.x is called, a.x calls the getter for class of a.x (Int). The getter of a.x returns data within a (class A).
    print(f'a.x = {a.x}')
    # When a.y is called, a.y calls the getter for class of a.y (Ten). The getter of a.y returns data within a (class A).
    print(f'a.y = {a.y}')
    # When type(a.y) is called, a.y is evaluate first, the __get__(a.y, a, None) is called, so a.y is evaluated to 10(int).
    # Then type(a.y) \cong type(10) \cong int
    print(f'type(a.y) = {type(a.y)}')

    ################################
    #Descriptor Example 2
    print('\nDescriptor Example 2')

    import logging
    logging.basicConfig(level=logging.INFO)

    class LoggedAgeAccess:  # class for Descriptor

        # obj is instance of class Person.
        def __get__(self, obj, objtype=None):
            value = obj._age
            logging.info('Accessing %r giving %r', 'age', value)
            return value

        # obj is instance of class Person.
        def __set__(self, obj, value):
            logging.info('Updating %r to %r', 'age', value)
            # this declares new private variable _age within obj
            # if _age does not exist
            # and assigns value to it
            obj._age = value

    class Person:
        # class variable (shared by all instances)
        # called by Person.age
        age = LoggedAgeAccess()     # instance of Descriptor

        def __init__(self, name, age):
            self.name = name
            # It attempts to assign to the attribute age
            # on the instance self.
            # Python looks up age on the class, 
            # finds the LoggedAgeAccess descriptor,
            # and triggers its __set__ method.
            # This correctly saves the data 
            # (e.g., into Person._age).
            self.age = age      # Calls __set__()

            # equivalent to 
            # age.__set__(self=age, obj=Person, value=age_param)

        def birthday(self):
            self.age += 1       # Calls __get__() and __set__()

    mary = Person('Mary', 30)

    # vars(obj) returns __dict__ attribute of obj,
    # which is dictionary containing all mutable attributes.
    print(f'vars(mary) = {vars(mary)}')

    print(f'mary.age = {mary.age}')

    print(f'run mary.birthday() {mary.birthday()}')
    ################################

    #Descriptor Example 2-1
    print('\nDescriptor Example 2-1')

    import logging
    logging.basicConfig(level=logging.INFO)

    class LoggedAgeAccess:  # class for Descriptor

        # obj is instance of class Person.
        def __get__(self, obj, objtype=None):

            # This is REQUIRED when __get__ is called by
            # LoggedAgeAccess.__get__  (as class method)
            # by __get_attribute__() in a different class
            if obj == None:
                return self # Return the descriptor object itself if accessed via Class

            value = obj._age
            logging.info('Accessing %r giving %r', 'age', value)
            return value

        # obj is instance of class Person.
        def __set__(self, obj, value):
            logging.info('Updating %r to %r', 'age', value)
            # this declares new private variable _age within obj
            # if _age does not exist
            # and assigns value to it
            obj._age = value

    class Person:
        # class variable (shared by all instances)
        # called by Person.age
        age = LoggedAgeAccess()     # instance of Descriptor

        def __init__(self, name, age_param):
            self.name = name

            #self.age = age      # Calls __set__()

            # equivalently:

            # In Python, Person is a class, 
            # but it is also an object. 
            # Specifically, it is an instance of type.

            # When you type Person.age, Python executes 
            # type.__getattribute__(Person, 'age').
            # or, implicitly equivalently
            # Person.__getattribute__('age')

            # 1) Search: It looks in Person.__dict__ for the key 'age'.

            # 2) Found: It finds the instance of LoggedAgeAccess.

            # 3) The Check (Crucial Step): Python inspects this found object. It asks: "Does this object have a __get__ method?"

            # 4) The Decision:

            # NO: (e.g., if age was just the integer 10): Python returns the object as-is.

            # YES: (e.g., your descriptor): Python says, "Aha! This is a descriptor. I am not supposed to give you the object; I am supposed to give you what the object produces."

            # 5) Execution: Python automatically calls LoggedAgeAccess_Instance.__get__(None, Person) and returns the result of that function.
            # 6) LoggedAgeAccess_Instance.__get__(None, Person) 
            #   returns LoggedAgeAccess_Instance according to
            #   our __get__ definition.
            #
            # 7) Person.age.__set__(obj=self, value=age_param)
            # is equivalent to
            # LoggedAgeAccess_Instance.__set__(obj=self, value=age_param)


            Person.age.__set__(obj=self, value=age_param)

        def birthday(self):
            #self.age += 1       # Calls __get__() and __set__()
            new_age = Person.age.__get__(obj=self) + 1
            Person.age.__set__(obj=self, value=new_age)

    mary = Person('Mary', 30)

    # vars(obj) returns __dict__ attribute of obj,
    # which is dictionary containing all mutable attributes.
    print(f'vars(mary) = {vars(mary)}')

    print(f'mary.age = {mary.age}')

    print(f'run mary.birthday() {mary.birthday()}')


    ################################
    #Descriptor Example 3
    print('\nDescriptor Example 3')
    class Property:

        # during init, recieve user defined getter/setter
        # for particular attribute of a class
        def __init__(self, fget=None, fset=None, fdel=None, doc=None):
            self.fget = fget    # usr defined getter
            self.fset = fset    # usr defined setter
            self.fdel = fdel    # usr defined deleter
            if doc is None and fget is not None:
                doc = fget.__doc__
            self.doc = doc

        # __set_name__ is automatically called when
        #   property = Property(fget, fset)
        #   initialization inside C.
        # owner: owning class from which Property is called
        #       = class C
        def __set_name__(self, owner, name):
            self.__name__ = name

        def __get__(self, obj, objtype=None):
            if obj is None:
                return self
            if self.fget is None:   # no usrdefined fget func
                raise AttributeError

            return self.fget(obj) # run usr defined getter from
                                  # obj on particular attribute

        def __set__(self, obj, val):
            if self.fset is None:   # no usrdefined fset func
                raise AttributeError

            self.fset(obj, val) # run usr defined setter from
                                # obj on particular attribute

        def __delete__(self, obj):
            if self.fdel is None:   # no usrdefined fdel func
                raise AttributeError

            self.fdel(obj)
        
        # return a copy of current Property method
        # with only one (getter or setter or deleter)
        # component updated.

        # copy with updated getter
        def getter(self, fget):
            # type(self) is class Property
            # therefore is equivalent to calling constructor
            # Property(...)
            return type(self)(fget, self.fset, self.fdel, self.__doc__)

        # copy with updated setter
        def setter(self, fset):
            return type(self)(self.fget, fset, self.fdel, self.__doc__)

        # copy with updated deleter
        def deleter(self, fdel):
            return type(self)(self.fget, self.fset, fdel, self.__doc__)

    
    class Person:

        # Define the implementations for getter and setter
        # for a private variable self._name
        def _get_name(self):
            print("Getting _name...")
            return self._name

        def _set_name(self, value):
            print(f'Setting _name to {value}')
            if not isinstance(value, str):
                raise ValueError('_name must be a string')
            self._name = value

        def _del_name(self):
            print('Deleting _name...')
            del self._name  # delete reference to object

        # creation of object name of class Property is done
        # during Definition Time
        # NOT during Runtime.
        name = Property(fget=_get_name, fset=_set_name, fdel=_del_name, doc=None)

        def __init__(self, name):
            # When running self.name = name at runtime, 
            # Python looks up name on the class, 
            # and name, an instance of class Property is called
            #, which triggers
            # Property.__set__()
            # instead of declaring a variable self.name.
            self.name = name
        

    # Triggers _set_name via Property.__set__
    p = Person("Alice")
    # Triggers _get_name via Property.__get__
    print(p.name)
    # Triggers _set_name
    p.name = "Bob"


    #############################
    print('\n redefining class Person equivalently...')
    # equivalent definition to class Person:
    class Person:

        # define getter for self._name
        # and declare 
        # name = Property(fget=name_function, fset=None, 
        #                   fdel=None, doc=None)
        @Property
        def name(self):
            print('Getting _name ...')
            return self._name

        # define getter for self._name
        # and
        # redefine name (an Property instance)
        # by adding a getter to the previous name object
        # using the Property.setter(self, fset) method
        # i.e.
        # name = name.setter(name_function)
        @name.setter
        def name(self, val):
            print(f'Setting _name as {val}')
            if not isinstance(val,str):
                raise ValueError
            self._name = val

        # define deleter for self._name
        # and
        # redefine name (an Property instance)
        # by adding deleter to the previous name object
        # using the Property.deleter(self, fdel) method
        @name.deleter
        def name(self):
            print(f'Deleting _name ...')
            del self._name

        def __init__(self, name):
            self._name = name
            # instead using self.name = name also works.


    # Triggers Person._set_name via Property.__set__
    p = Person("Alice")
    # Triggers Person._get_name via Property.__get__
    print('p.name = {p.name}')
    # Triggers Person._set_name
    p.name = "Bob"
    print('p.name = {p.name}')
    # Triggers Person._del_name via Property.__del__
    del p.name
    try:
        print(p.name)
    except AttributeError:
        print("Name successfully deleted (AttributeError caught).")


    ##########################3
    print('\nSimplist example of predefined class property:')
    class C:
    
        # x becomes instance of class property (predefined)
        # with getter as defined here
        @property
        def x(self):
            return self._x

        # x becomes new instance of class property
        # with previous getter and new setter as defined here
        @x.setter
        def x(self, value):
            print(f'Setting C._x as {value} ...')
            self._x = value

        # x becomes new instance of class property
        # with previous getter & setter, new deleter
        @x.deleter
        def x(self):
            print('Deleting C._x ...')
            del self._x

        def __init__(self):
            self.x = None  # call setter method of x
                            # x is instance of class property

    c = C()
    c.x = 3
    print(f'c.x = {c.x}')
    del c.x
    try:
        print(c.x)
    except AttributeError:
        print('c.x is successfully deleted')

    print('\nend explaining_descriptors_examples')




def explaining_decorators_example():
    print('\nstart explaining_decorators_example()')

    #############################
    print('\ndecorators example 1:') 
    def babys_first_deco(func):
        return print


    ## This below is equivalent to 
    #
    #   @babys_first_deco
    #   def do_stuff(a, b, c):
    #       return a, b, c
    #
    #   do_stuff(1,2,3)

    def do_stuff(a, b, c):
        return a, b, c

    # do_stuff() is equivalent to print().
    # The original do_stuff is replaced by print() function.
    do_stuff = babys_first_deco(do_stuff)

    print(f'return values of do_stuff(1,2,3): {do_stuff(1,2,3)}')

    # which is equivalent to
    decorated_function = babys_first_deco(do_stuff)

    print(f'return values of do_stuff(1,2,3): {decorated_function(1,2,3)}')

    #################################
    print('\ndecorators example 2:')

    def decorator2(func):

        def wrapper(*args):
            print(f'Arguments are: ', args)
            return func(*args)

        return wrapper

    def do_stuff(a, b, c):
        return a, b, c

    decorated_function2 = decorator2(do_stuff)
    print(f'return values of decorated_function2(1,2,3): {decorated_function2(1,2,3)}')


    print('end explaining_decorators_example()')

#explaining_decorators_example()
explaining_descriptors_examples()
